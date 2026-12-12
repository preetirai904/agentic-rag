"""Document loading and chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf"}


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    position: int
    metadata: dict = field(default_factory=dict)


def load_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader  # lazy import

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(path: str | Path) -> dict[str, str]:
    """Load one file or every supported file in a directory (recursively)."""
    root = Path(path)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)
    docs = {}
    for f in files:
        text = clean_text(load_file(f))
        if text:
            docs[f.name] = text
    return docs


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, source: str, chunk_size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Sentence-aware sliding-window chunking.

    Sentences are packed into windows of roughly ``chunk_size`` words; the next
    window starts ``overlap`` words before the end of the previous one, so facts
    that straddle a boundary are not lost.
    """
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    sentences = split_sentences(text)
    chunks: list[Chunk] = []
    current: list[str] = []
    count = 0

    def flush():
        body = " ".join(current).strip()
        if body:
            cid = hashlib.md5(f"{source}:{len(chunks)}:{body}".encode()).hexdigest()[:10]
            chunks.append(Chunk(id=cid, text=body, source=source, position=len(chunks)))

    for sent in sentences:
        words = len(sent.split())
        if current and count + words > chunk_size:
            flush()
            # carry the tail of the previous chunk forward as overlap
            tail, tail_count = [], 0
            for s in reversed(current):
                n = len(s.split())
                if tail_count + n > overlap:
                    break
                tail.insert(0, s)
                tail_count += n
            current, count = tail, tail_count
        current.append(sent)
        count += words
    flush()
    return chunks


def chunk_documents(docs: dict[str, str], chunk_size: int, overlap: int) -> list[Chunk]:
    out: list[Chunk] = []
    for name, text in docs.items():
        out.extend(chunk_text(text, name, chunk_size, overlap))
    return out
