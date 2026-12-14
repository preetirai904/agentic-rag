# 🔎 Agentic RAG: Multi-Agent Research Assistant

![CI](https://github.com/preetirai904/agentic-rag/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://agentic-rag-preeti.streamlit.app)

**🚀 Try the live demo:** https://agentic-rag-preeti.streamlit.app

A production-style **Agentic Retrieval-Augmented Generation (RAG)** system. Four specialised AI agents work together to answer questions over your own documents (PDF, TXT, Markdown) with **cited, fact-checked answers**, and the system **corrects itself** when the evidence is weak.

> Runs fully **offline with no API key** for demos and tests, and switches to **Claude, OpenAI or a local Ollama model** with one environment variable.

---

## ✨ Features

| Area | What's inside |
|------|---------------|
| 🤖 **Multi-agent orchestration** | Planner → Researcher → Writer → Critic, run as a state graph with conditional loops |
| 🔁 **Self-correcting (Corrective RAG)** | Critic detects unsupported claims, rewrites the query and searches again |
| 🔍 **Hybrid search** | BM25 (sparse, implemented from scratch) + semantic embeddings (dense), fused with **Reciprocal Rank Fusion** |
| 🎯 **MMR re-ranking** | Maximal Marginal Relevance removes near-duplicate passages |
| 🛡️ **Hallucination detection** | Numeric grounding score + LLM-as-a-judge verdict |
| 📎 **Citations** | Every sentence points to its source passage `[n]` |
| 🔌 **Provider-agnostic LLM** | `offline`, `anthropic`, `openai` (and any OpenAI-compatible API), `ollama` |
| 📊 **Evaluation** | Hit@k, MRR, keyword recall, groundedness on a golden dataset |
| 🧠 **Observability** | Full agent trace for every answer |
| 🚀 **Deployable** | FastAPI REST API, Streamlit UI, CLI, Docker, GitHub Actions CI |

## 🏗️ Architecture

```mermaid
flowchart LR
    Q([User question]) --> P[🧭 Planner Agent<br/>splits into sub-questions]
    P --> R[🔍 Researcher Agent<br/>hybrid retrieval]
    R --> W[✍️ Writer Agent<br/>cited answer]
    W --> C{🛡️ Critic Agent<br/>grounded?}
    C -- pass --> A([Answer + citations + trace])
    C -- fail --> RW[Rewrite query] --> R

    subgraph Hybrid Retrieval
      B[BM25 sparse] --> F[Reciprocal Rank Fusion]
      D[Dense embeddings] --> F
      F --> M[MMR re-ranking]
    end
    R -.-> B & D
```

**Ingestion:** documents → cleaning → sentence-aware sliding-window chunking (with overlap) → BM25 index + embedding matrix → saved to disk.

## 📁 Project structure

```
agentic-rag/
├── src/agentic_rag/
│   ├── agents/            # Planner, Researcher, Writer, Critic + prompts
│   ├── retrieval/         # BM25, dense embeddings, hybrid RRF + MMR
│   ├── ingest.py          # loading (PDF/TXT/MD) and chunking
│   ├── llm.py             # Anthropic / OpenAI / Ollama / offline clients
│   ├── pipeline.py        # agent state graph with self-correction loop
│   ├── evaluation.py      # Hit@k, MRR, grounding metrics
│   ├── api.py             # FastAPI service
│   └── cli.py             # command-line interface
├── ui/app.py              # Streamlit chat UI
├── data/sample_docs/      # demo knowledge base
├── eval/eval_set.json     # golden evaluation questions
├── tests/                 # pytest suite
├── Dockerfile
└── .github/workflows/ci.yml
```

## ⚙️ Requirements

- Python **3.10+**
- No GPU needed. Runs on any normal laptop.
- Optional: an API key for Anthropic or OpenAI, **or** [Ollama](https://ollama.com) for free local models.

## 🚀 Quick start

```bash
git clone https://github.com/preetirai904/agentic-rag.git
cd agentic-rag
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[api,ui,dev]"

# 1. Index the documents (use your own folder of PDFs/notes too)
agentic-rag ingest data/sample_docs

# 2. Ask a question (offline mode, no key needed)
agentic-rag ask "What is hybrid search and how does the critic agent prevent hallucinations?" --trace

# 3. Interactive chat
agentic-rag chat
```

### Use a real LLM

```bash
cp .env.example .env
# then edit .env, for example:
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-key
```

Or free and local: install Ollama, run `ollama pull llama3.1`, then set `LLM_PROVIDER=ollama`.

### Web UI

```bash
streamlit run ui/app.py
```

Upload your PDFs, click **Build index** and chat. Each answer shows its grounding score, critic verdict, sources and the full agent trace.

### REST API

```bash
uvicorn agentic_rag.api:app --reload
# Swagger docs: http://localhost:8000/docs
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is Reciprocal Rank Fusion?", "include_trace": true}'
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Status, active provider, index state |
| `/ingest` | POST | Upload files (multipart) and rebuild the index |
| `/ask` | POST | `{"question": "...", "include_trace": false}` |

### Docker

```bash
docker build -t agentic-rag .
docker run -p 8000:8000 -e LLM_PROVIDER=offline agentic-rag
```

## 📊 Evaluation

```bash
python -m agentic_rag.evaluation
```

Results on the bundled golden set (offline mode):

| Metric | Score |
|--------|-------|
| Hit rate @k | **1.00** |
| MRR | **1.00** |
| Keyword recall | 0.85 |
| Groundedness | **1.00** |

## 🧪 Tests

```bash
pytest -v
```

Covers chunking, BM25, RRF, hybrid retrieval, index persistence, the planner, hallucination detection, the self-correction loop, evaluation metrics and the API.

## 🧠 Example output

```
Q: What is hybrid search and how does the critic agent prevent hallucinations?
----------------------------------------------------------------------
Hybrid search combines sparse and dense retrieval to get the strengths of both [1].
Benchmarks show that hybrid search usually beats either method alone [1].
A critic agent can check facts, find missing information and request another attempt [2].

Sources:
  [1] vector_search.md
  [2] ai_agents.md

Critic: PASSED | grounding 1.00 | iterations 1
```

## 🔧 Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `LLM_PROVIDER` | `offline` | `offline`, `anthropic`, `openai`, `ollama` |
| `LLM_MODEL` | provider default | Model name |
| `TOP_K` | `5` | Passages retrieved per query |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `120` / `30` | Words per chunk / overlap |
| `MAX_ITERATIONS` | `2` | Self-correction rounds |

## 🗺️ Roadmap

- [ ] Cross-encoder re-ranker
- [ ] Streaming responses
- [ ] Vector database backends (Qdrant, pgvector)
- [ ] Conversation memory for follow-up questions
- [ ] MCP server so other AI apps can use this as a tool

## 👩‍💻 Author

**Preeti Rai**: AI Engineer · B.Tech CSE (AI), Medi-Caps University

## 📄 License

MIT
