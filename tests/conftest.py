import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_rag import AgenticRAG, Settings  # noqa: E402

DOCS = ROOT / "data" / "sample_docs"


@pytest.fixture(scope="session")
def rag(tmp_path_factory):
    s = Settings(llm_provider="offline", index_dir=str(tmp_path_factory.mktemp("index")))
    r = AgenticRAG(s)
    r.ingest(DOCS)
    return r
