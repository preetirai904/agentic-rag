"""REST API (FastAPI).

Run:  uvicorn agentic_rag.api:app --reload
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from agentic_rag import __version__
from agentic_rag.ingest import SUPPORTED
from agentic_rag.pipeline import AgenticRAG

app = FastAPI(title="Agentic RAG API", version=__version__,
              description="Multi-agent Retrieval-Augmented Generation with self-correction")
rag = AgenticRAG()
try:
    rag.load_index()
except FileNotFoundError:
    pass


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["What is hybrid search?"])
    include_trace: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "provider": rag.llm.name, "index_loaded": rag.retriever is not None}


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            name = Path(f.filename or "").name
            if Path(name).suffix.lower() not in SUPPORTED:
                raise HTTPException(400, f"Unsupported file type: {name}. Use {sorted(SUPPORTED)}")
            with open(Path(tmp) / name, "wb") as out:
                shutil.copyfileobj(f.file, out)
        chunks = rag.ingest(tmp)
    return {"indexed_files": len(files), "chunks": chunks}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    if rag.retriever is None:
        raise HTTPException(409, "No documents indexed yet. POST files to /ingest first.")
    result = rag.ask(req.question).to_dict()
    if not req.include_trace:
        result.pop("trace")
    return result
