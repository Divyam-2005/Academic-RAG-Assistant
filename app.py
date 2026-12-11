import os
import re
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- Page Configuration ---
st.set_page_config(page_title="Academic RAG Assistant", layout="wide")
st.title("📚 Academic RAG Assistant")
st.caption("Upload technical textbooks or research papers and chat with them using local embeddings & Groq LLM.")

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    groq_api_key = st.text_input("Groq API Key:", type="password", help="Get your API key from https://console.groq.com/")
    
    selected_model = st.selectbox(
        "Select Model:",
        [
            "openai/gpt-oss-120b",
            "qwen-2.5-32b",
            "llama-3.3-70b-versatile",
            "mixtral-8x7b-32768"
        ]
    )
    
    temperature = st.slider("Temperature:", min_value=0.0, max_value=1.0, value=0.2, step=0.05)

    st.markdown("---")
    st.header("📄 Document Management")
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    build_button = st.button("Build / Update Vector Store", type="primary")

# --- Initialize Embeddings ---
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

embeddings = load_embeddings()

# --- Ultimate LaTeX Sanitizer Pipeline ---
def _is_escaped(text: str, pos: int) -> bool:
    """Return True if the character at `pos` is preceded by an odd number of backslashes."""
    backslashes = 0
    idx = pos - 1
    while idx >= 0 and text[idx] == "\\":
        backslashes += 1
        idx -= 1
    return (backslashes % 2) == 1


def _protect_code_segments(text: str):
    """Replace fenced code blocks and inline code spans with private-use placeholders."""
    placeholders = []

    def _store(match):
        idx = len(placeholders)
        placeholders.append(match.group(0))
        return f"\uE000CODE_{idx}\uE001"

    text = re.sub(r"```[\s\S]*?```", _store, text)
    text = re.sub(r"`[^`\n]+`", _store, text)
    return text, placeholders


def _restore_code_segments(text: str, placeholders) -> str:
    for idx, original in enumerate(placeholders):
        text = text.replace(f"\uE000CODE_{idx}\uE001", original)
    return text


def _clean_math_body(body: str) -> str:
    """Normalize math body: strip stray unescaped $, fix \\& outside \\text{}, collapse blank lines."""
    # Fix escaped ampersands outside \text{...} (KaTeX alignment uses &, not \&)
    body = re.sub(
        r"\\text\{[^}]*\}|\\&",
        lambda m: "&" if m.group(0) == r"\&" else m.group(0),
        body,
    )
    # Remove stray unescaped single/double $ inside math environments
    cleaned = []
    i = 0
    while i < len(body):
        if body[i] == "$" and not _is_escaped(body, i):
            i += 1
            continue
        cleaned.append(body[i])
        i += 1
    body = "".join(cleaned)
    # Collapse accidental blank lines inside math blocks
    body = re.sub(r"\n\s*\n", "\n", body)
    return body


def _find_matching_env_end(text: str, begin_end_pos: int, env_name: str):
    """Find the end index of the matching \\end{env_name}, respecting nested environments."""
    depth = 1
    pattern = re.compile(r"\\(begin|end)\{([a-zA-Z*]+)\}")
    for match in pattern.finditer(text, begin_end_pos):
        if _is_escaped(text, match.start()):
            continue
        kind, name = match.group(1), match.group(2)
        if name == env_name:
            if kind == "begin":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return match.end()
    return None


def _contains_markdown_trap(content: str, is_display: bool) -> bool:
    """Detect trapped Markdown syntax or invalid KaTeX constructs inside math delimiters."""
    if not content or not content.strip():
        return True
    if not is_display and ("\n" in content or content[0].isspace() or content[-1].isspace()):
        return True
    if is_display and re.search(r"\n\s*\n", content):
        return True
    if re.search(r"(?m)^\s*#{1,6}(?:\s|$)", content):
        return True
    if re.search(r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,}|={3,})\s*$", content):
        return True
    if "```" in content:
        return True
    for match in re.finditer(r"#", content):
        if not _is_escaped(content, match.start()):
            return True
    if re.search(r"\*\*[^*\n]+\*\*", content):
        return True
    return False


def _balanced_braces_and_envs(content: str) -> bool:
    """Verify unescaped { } braces and \\begin{env}/\\end{env} pairs are balanced."""
    depth = 0
    for i, ch in enumerate(content):
        if ch == "{" and not _is_escaped(content, i):
            depth += 1
        elif ch == "}" and not _is_escaped(content, i):
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False

    env_stack = []
    for match in re.finditer(r"\\(begin|end)\{([a-zA-Z*]+)\}", content):
        if _is_escaped(content, match.start()):
            continue
        kind, env_name = match.group(1), match.group(2)
        if kind == "begin":
            env_stack.append(env_name)
        else:
            if not env_stack or env_stack[-1] != env_name:
                return False
            env_stack.pop()
    return len(env_stack) == 0


def _find_closing_delimiter(text: str, start_pos: int, delim: str, allow_newlines: bool):
    """Find the next unescaped matching delimiter (`$` or `$$`), skipping \\begin{...}...\\end{...}."""
    env_begin_re = re.compile(r"\\begin\{([a-zA-Z*]+)\}")
    i = start_pos
    n = len(text)
    while i < n:
        env_match = env_begin_re.match(text, i)
        if env_match and not _is_escaped(text, i):
            end_pos = _find_matching_env_end(text, env_match.end(), env_match.group(1))
            if end_pos is not None:
                i = end_pos
                continue
        if text[i] == "$" and not _is_escaped(text, i):
            is_double = (i + 1 < n and text[i + 1] == "$")
            if delim == "$$" and is_double:
                return i
            if delim == "$" and not is_double:
                return i
            if delim == "$$" and not is_double:
                # Single $ inside $$...$$; let caller decide
                i += 1
                continue
            return None
        if not allow_newlines and text[i] == "\n":
            return None
        i += 1
    return None


def fix_latex_delimiters(text: str) -> str:
    if not text:
        return text

    text, code_placeholders = _protect_code_segments(text)

    # 1. Safely replace \( \) and \[ \] with $ and $$
    # Preserve even backslash counts (e.g., \\[4pt] LaTeX newlines and \\( literals)
    text = re.sub(r"(?<!\\)((?:\\\\)*)\\\(", r"\1$", text)
    text = re.sub(r"(?<!\\)((?:\\\\)*)\\\)", r"\1$", text)
    text = re.sub(r"(?<!\\)((?:\\\\)*)\\\[", r"\1$$", text)
    text = re.sub(r"(?<!\\)((?:\\\\)*)\\\]", r"\1$$", text)

    # 2. Split adjacent display blocks like $$a$$$$b$$ before collapsing 3+ dollar signs
    text = re.sub(r"(?<=\S)(?<!\\)\${4,}(?=\S)", "$$\n$$", text)
    text = re.sub(r"(?<!\\)\${3,}", "$$", text)

    # 3. Escape obvious currency values outside math (e.g., $50 million, $100.)
    text = re.sub(
        r"(?<!\\)(?<!\$)\$(\d+(?:,\d{3})*(?:\.\d+)?[kKmMbBtT]?)(?=\s+[a-zA-Z]{2,}|[.;:!?)]|$)",
        r"\\$\1",
        text,
    )

    # 4. Single-pass normalization for $$...$$, $...$, and bare \begin{env}...\end{env}
    display_envs = {
        "aligned", "align", "align*", "equation", "equation*",
        "gather", "gather*", "split", "multline", "multline*",
        "eqnarray", "eqnarray*",
    }
    env_begin_re = re.compile(r"\\begin\{([a-zA-Z*]+)\}")

    out = []
    i = 0
    n = len(text)
    while i < n:
        # Handle $$ ... $$
        if text.startswith("$$", i) and not _is_escaped(text, i):
            close_pos = _find_closing_delimiter(text, i + 2, "$$", allow_newlines=True)
            if close_pos is not None:
                inner = text[i + 2:close_pos]
                if not re.search(r"\n\s*\n", inner) and not re.search(r"(?m)^\s*(?:#{1,6}(?:\s|$)|(?:-{3,}|\*{3,}|_{3,}|={3,})\s*$)", inner):
                    cleaned_inner = _clean_math_body(inner)
                    out.append(f"$${cleaned_inner}$$")
                    i = close_pos + 2
                    continue
            out.append("$$")
            i += 2
            continue

        # Handle $ ... $
        if text[i] == "$" and not _is_escaped(text, i):
            # Scan for matching single $, jumping over \begin{env}...\end{env}
            close_pos = None
            j = i + 1
            while j < n:
                env_match = env_begin_re.match(text, j)
                if env_match and not _is_escaped(text, j):
                    end_pos = _find_matching_env_end(text, env_match.end(), env_match.group(1))
                    if end_pos is not None:
                        j = end_pos
                        continue
                if text[j] == "$" and not _is_escaped(text, j):
                    if j + 1 < n and text[j + 1] == "$":
                        j = n
                        break
                    close_pos = j
                    break
                j += 1

            if close_pos is not None:
                inner = text[i + 1:close_pos]
                has_env = env_begin_re.search(inner)
                has_trap = (
                    re.search(r"\n\s*\n", inner)
                    or re.search(r"(?m)^\s*(?:#{1,6}(?:\s|$)|(?:-{3,}|\*{3,}|_{3,}|={3,})\s*$)", inner)
                    or re.search(r"\*\*[^*\n]+\*\*", inner)
                )
                if not has_trap:
                    if has_env and ("\n" in inner or has_env.group(1) in display_envs):
                        cleaned_inner = _clean_math_body(inner).strip()
                        out.append(f"\n$$\n{cleaned_inner}\n$$\n")
                        i = close_pos + 1
                        continue
                    if "\n" not in inner and inner.strip():
                        cleaned_inner = _clean_math_body(inner).strip()
                        out.append(f"${cleaned_inner}$")
                        i = close_pos + 1
                        continue

            out.append("$")
            i += 1
            continue

        # Handle bare \begin{env}...\end{env} outside $ / $$
        env_match = env_begin_re.match(text, i)
        if env_match and not _is_escaped(text, i):
            env_name = env_match.group(1)
            end_pos = _find_matching_env_end(text, env_match.end(), env_name)
            if end_pos is not None:
                env_block = _clean_math_body(text[i:end_pos])
                out.append(f"\n$$\n{env_block}\n$$\n")
                i = end_pos
                continue

        out.append(text[i])
        i += 1

    text = "".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return _restore_code_segments(text, code_placeholders)


def validate_and_escape_latex(text: str) -> str:
    """Final safety net: ensure balanced, well-formed $ / $$ blocks; escape broken $ as \\$."""
    if not text:
        return text

    text, code_placeholders = _protect_code_segments(text)

    # Tokenize all unescaped $$ and $ delimiters
    tokens = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "$" and not _is_escaped(text, i):
            if i + 1 < n and text[i + 1] == "$":
                tokens.append((i, i + 2, "$$"))
                i += 2
            else:
                tokens.append((i, i + 1, "$"))
                i += 1
        else:
            i += 1

    if not tokens:
        return _restore_code_segments(text, code_placeholders)

    def _is_valid_block(start_idx: int, end_idx: int, is_display: bool) -> bool:
        content = text[tokens[start_idx][1]:tokens[end_idx][0]]
        if _contains_markdown_trap(content, is_display=is_display):
            return False
        if not _balanced_braces_and_envs(content):
            return False
        # Display $$...$$ cannot contain stray unescaped single $ tokens
        if is_display and end_idx - start_idx > 1:
            return False
        return True

    escape_indices = set()
    t_idx = 0
    num_tokens = len(tokens)
    while t_idx < num_tokens:
        _, _, kind = tokens[t_idx]
        if kind == "$$":
            # Look ahead for next $$ token
            match_idx = None
            for k in range(t_idx + 1, num_tokens):
                if tokens[k][2] == "$$":
                    match_idx = k
                    break
            if match_idx is None:
                escape_indices.add(t_idx)
                t_idx += 1
                continue

            if _is_valid_block(t_idx, match_idx, is_display=True):
                t_idx = match_idx + 1
                continue

            # If match_idx validly pairs with a subsequent $$, rescue match_idx by escaping only t_idx
            next_dd = None
            for k in range(match_idx + 1, num_tokens):
                if tokens[k][2] == "$$":
                    next_dd = k
                    break
            if next_dd is not None and _is_valid_block(match_idx, next_dd, is_display=True):
                escape_indices.add(t_idx)
                t_idx += 1
            else:
                for k in range(t_idx, match_idx + 1):
                    escape_indices.add(k)
                t_idx = match_idx + 1
        else:
            # Single $ token
            if t_idx + 1 >= num_tokens or tokens[t_idx + 1][2] != "$":
                escape_indices.add(t_idx)
                t_idx += 1
                continue

            match_idx = t_idx + 1
            if _is_valid_block(t_idx, match_idx, is_display=False):
                t_idx = match_idx + 1
                continue

            # If match_idx validly pairs with the next single $, rescue it
            if (
                match_idx + 1 < num_tokens
                and tokens[match_idx + 1][2] == "$"
                and _is_valid_block(match_idx, match_idx + 1, is_display=False)
            ):
                escape_indices.add(t_idx)
                t_idx = match_idx
            else:
                escape_indices.add(t_idx)
                escape_indices.add(match_idx)
                t_idx = match_idx + 1

    if escape_indices:
        rebuilt = []
        last_pos = 0
        for idx in sorted(escape_indices):
            start, end, kind = tokens[idx]
            rebuilt.append(text[last_pos:start])
            rebuilt.append(r"\$\$" if kind == "$$" else r"\$")
            last_pos = end
        rebuilt.append(text[last_pos:])
        text = "".join(rebuilt)

    return _restore_code_segments(text, code_placeholders)

# --- Vector Store Processing ---
if build_button:
    if not uploaded_files:
        st.sidebar.error("Please upload at least one PDF file.")
    else:
        with st.spinner("Processing documents and generating embeddings..."):
            all_docs = []
            for file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(file.read())
                    tmp_path = tmp_file.name
                
                try:
                    loader = PyMuPDFLoader(tmp_path)
                    docs = loader.load()
                    for doc in docs:
                        doc.metadata["source_name"] = file.name
                    all_docs.extend(docs)
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            split_docs = text_splitter.split_documents(all_docs)

            vectorstore = FAISS.from_documents(split_docs, embeddings)
            st.session_state.vectorstore = vectorstore
            st.sidebar.success(f"Processed {len(all_docs)} pages into {len(split_docs)} chunks!")

# --- Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! Input your Groq API key and upload study materials on the left to start."}
    ]

for msg in st.session_state.messages:
    if msg["role"] == "assistant":
        st.chat_message("assistant").markdown(validate_and_escape_latex(msg["content"]))
    else:
        st.chat_message(msg["role"]).write(msg["content"])

if user_query := st.chat_input("Ask a question about your uploaded documents..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.chat_message("user").write(user_query)

    if "vectorstore" not in st.session_state:
        st.error("Please upload and process PDF documents first.")
    elif not groq_api_key:
        st.error("Please provide a valid Groq API key in the sidebar.")
    else:
        with st.chat_message("assistant"):
            with st.spinner("Analyzing sources and generating answer..."):
                llm = ChatGroq(
                    groq_api_key=groq_api_key,
                    model_name=selected_model,
                    temperature=temperature
                )

                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 8})
                retrieved_docs = retriever.invoke(user_query)

                def format_docs(docs):
                    return "\n\n".join(doc.page_content for doc in docs)

                context_text = format_docs(retrieved_docs)

                # STRICT DOCUMENT-GROUNDED PROMPT
                prompt = ChatPromptTemplate.from_messages([
                    ("system", (
                        "You are a strict document-grounded academic research assistant.\n"
                        "Answer the user's question ONLY using the facts, definitions, formulas, and statements explicitly present in the provided Context below.\n\n"
                        "STRICT GROUNDING RULES (NO EXCEPTIONS):\n"
                        "1. You are STRICTLY FORBIDDEN from using outside knowledge, general knowledge, prior training knowledge, assumptions, extrapolation, today's date, current events, or external company policies.\n"
                        "2. Do NOT infer, speculate, or fill in missing details that are not explicitly stated in the Context.\n"
                        "3. If the provided Context does not explicitly contain the answer to the question, you MUST reply ONLY with the exact sentence:\n"
                        "I cannot find this information in the uploaded documents.\n"
                        "4. Do not add any explanation, apology, caveat, or extra text when the answer is missing from the Context.\n\n"
                        "RESPONSE DEPTH & STRUCTURE (WHEN PRESENT IN CONTEXT):\n"
                        "1. When the topic IS present in the Context, synthesize a comprehensive, detailed, and well-structured academic explanation rather than a brief 1-2 sentence summary.\n"
                        "2. Incorporate ALL relevant concepts, definitions, intuition, step-by-step derivations, examples, and equations found across the retrieved Context chunks (without adding any ungrounded outside facts).\n"
                        "3. Organize detailed explanations clearly using Markdown headings (e.g., ## / ###) and bullet points where appropriate.\n\n"
                        "CRITICAL LATEX FORMATTING INSTRUCTIONS FOR STREAMLIT:\n"
                        "1. ALWAYS use $ for inline math (e.g., $x = 2$).\n"
                        "2. ALWAYS use $$ for block/display math (e.g., $$y = mx + b$$).\n"
                        "3. For multi-line equations, ALWAYS use \\begin{{aligned}} ... \\end{{aligned}} wrapped strictly in $$.\n"
                        "4. NEVER place $ or $$ inside an aligned environment.\n"
                        "5. NEVER use \\( or \\) or \\[ or \\]. ONLY use $ and $$.\n"
                        "6. NEVER use \\& for alignment, use &.\n\n"
                        "Context:\n{context}"
                    )),
                    ("human", "{question}")
                ])

                if not context_text.strip():
                    answer = "I cannot find this information in the uploaded documents."
                else:
                    chain = prompt | llm | StrOutputParser()
                    answer = chain.invoke({
                        "context": context_text,
                        "question": user_query
                    })

                clean_answer = validate_and_escape_latex(fix_latex_delimiters(answer))

                st.markdown(clean_answer)
                st.session_state.messages.append({"role": "assistant", "content": clean_answer})

                if retrieved_docs:
                    with st.expander("📌 Source Metadata Citations"):
                        for i, doc in enumerate(retrieved_docs, 1):
                            source = doc.metadata.get("source_name", "Unknown Document")
                            page = doc.metadata.get("page", 0) + 1
                            st.markdown(f"**[{i}] {source}** — *Page {page}*")
                            st.caption(f'"{doc.page_content[:200]}..."')