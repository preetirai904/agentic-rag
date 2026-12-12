"""Streamlit web UI.  Run:  streamlit run ui/app.py"""

import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the app run without `pip install` (e.g. on Streamlit Cloud)

from agentic_rag import AgenticRAG, Settings  # noqa: E402

SAMPLE_DOCS = ROOT / "data" / "sample_docs"

st.set_page_config(page_title="Agentic RAG", page_icon="🔎", layout="wide")
st.title("🔎 Agentic RAG Research Assistant")
st.caption("Planner → Researcher → Writer → Critic, with hybrid search and self-correction")

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("LLM provider", ["offline", "anthropic", "openai", "ollama"])
    model = st.text_input("Model (optional)")
    top_k = st.slider("Passages per query (top-k)", 2, 10, 5)
    max_iter = st.slider("Max self-correction rounds", 0, 3, 2)
    st.divider()
    uploads = st.file_uploader("Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    use_samples = st.checkbox("Use sample documents", value=not uploads)
    build = st.button("Build index", type="primary")

settings = Settings.from_env()
settings.llm_provider, settings.llm_model = provider, model
settings.top_k, settings.max_iterations = top_k, max_iter

# First visit: index the sample documents automatically so the demo is ready to chat.
build = build or "rag" not in st.session_state

if build:
    try:
        rag = AgenticRAG(settings)
        with st.spinner("Chunking and indexing..."):
            if uploads:
                with tempfile.TemporaryDirectory() as tmp:
                    for f in uploads:
                        (Path(tmp) / Path(f.name).name).write_bytes(f.getbuffer())
                    n = rag.ingest(tmp, save=False)
            elif use_samples:
                n = rag.ingest(SAMPLE_DOCS, save=False)
            else:
                st.warning("Upload files or tick 'Use sample documents'.")
                st.stop()
        st.session_state.rag = rag
        st.session_state.history = []
        st.sidebar.success(f"Indexed {n} chunks")
    except Exception as e:  # show configuration errors such as a missing API key
        st.sidebar.error(str(e))

if "rag" not in st.session_state:
    st.info("👈 Choose documents and click **Build index** to start.")
    st.stop()

rag: AgenticRAG = st.session_state.rag
rag.settings.top_k, rag.settings.max_iterations = top_k, max_iter

for item in st.session_state.history:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["answer"])

question = st.chat_input("Ask a question about your documents")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Agents are working..."):
            resp = rag.ask(question)
        st.write(resp.answer)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Grounding", f"{resp.grounding_score:.0%}")
        c2.metric("Critic", "Pass ✅" if resp.passed_critic else "Low ⚠️")
        c3.metric("Iterations", resp.iterations)
        c4.metric("Latency", f"{resp.latency_ms:.0f} ms")
        with st.expander("📚 Sources"):
            for c in resp.citations:
                st.markdown(f"**[{c.number}] {c.source}** — score `{c.score}`")
                st.caption(c.text)
        with st.expander("🧠 Agent trace"):
            st.json(resp.trace)
    st.session_state.history.append({"question": question, "answer": resp.answer})
