import pytest

from agentic_rag.ingest import chunk_text
from agentic_rag.retrieval import BM25Retriever, HybridRetriever, reciprocal_rank_fusion
from agentic_rag.text import tokenize


def test_tokenize_removes_stopwords_and_stems():
    assert tokenize("The models are learning") == ["model", "learn"]


def test_chunking_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_text(text, "doc.txt", chunk_size=50, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 55 for c in chunks)
    # the last sentence of one chunk reappears at the start of the next (overlap)
    assert chunks[0].text.split(".")[-2].strip() in chunks[1].text


def test_chunking_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("hello world.", "d", chunk_size=10, overlap=10)


def test_bm25_ranks_keyword_match_first():
    bm25 = BM25Retriever().fit(["cats purr softly", "dogs bark loudly", "the stock market fell"])
    assert bm25.search("why do dogs bark")[0][0] == 1


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 3]], k=60)
    assert fused[1] == fused[2] > fused[3]


def test_hybrid_finds_correct_source(rag):
    hits = rag.retriever.search("How does reciprocal rank fusion work?", k=3)
    assert hits[0].chunk.source == "vector_search.md"


def test_index_save_and_load(rag, tmp_path):
    rag.retriever.save(tmp_path)
    loaded = HybridRetriever.load(tmp_path)
    assert len(loaded.chunks) == len(rag.retriever.chunks)
    assert loaded.search("MCP protocol", k=1)[0].chunk.source == "ai_agents.md"
