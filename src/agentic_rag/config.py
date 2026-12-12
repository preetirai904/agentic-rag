"""Central configuration, loaded from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader so the project has no hard dependency on python-dotenv."""
    env_file = Path(path)
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Settings:
    # LLM provider: "anthropic", "openai", "ollama" or "offline" (no API key needed)
    llm_provider: str = "offline"
    llm_model: str = ""
    temperature: float = 0.1
    max_tokens: int = 1024

    # Chunking
    chunk_size: int = 120          # words per chunk
    chunk_overlap: int = 30        # words shared between neighbouring chunks

    # Retrieval
    top_k: int = 5
    rrf_k: int = 60                # Reciprocal Rank Fusion constant
    mmr_lambda: float = 0.7        # relevance vs. diversity trade-off
    embedding_dim: int = 128

    # Agent loop
    max_iterations: int = 2        # self-correction rounds allowed by the critic
    grounding_threshold: float = 0.5

    index_dir: str = ".index"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        s = cls()
        s.llm_provider = os.getenv("LLM_PROVIDER", s.llm_provider).lower()
        s.llm_model = os.getenv("LLM_MODEL", s.llm_model)
        s.temperature = float(os.getenv("LLM_TEMPERATURE", s.temperature))
        s.top_k = int(os.getenv("TOP_K", s.top_k))
        s.chunk_size = int(os.getenv("CHUNK_SIZE", s.chunk_size))
        s.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", s.chunk_overlap))
        s.max_iterations = int(os.getenv("MAX_ITERATIONS", s.max_iterations))
        s.index_dir = os.getenv("INDEX_DIR", s.index_dir)
        return s
