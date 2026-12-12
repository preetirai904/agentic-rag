"""Agent orchestration as a small state graph:

    plan -> research -> write -> critique --pass--> END
                ^                   |
                +---- rewrite <-----+ fail (and iterations left)

Every step is recorded in ``trace`` so the reasoning is fully observable.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from agentic_rag.agents import CriticAgent, PlannerAgent, ResearcherAgent, WriterAgent
from agentic_rag.config import Settings
from agentic_rag.ingest import chunk_documents, load_documents
from agentic_rag.llm import LLM, build_llm
from agentic_rag.retrieval import HybridRetriever, SearchResult


@dataclass
class Citation:
    number: int
    source: str
    text: str
    score: float


@dataclass
class RAGResponse:
    question: str
    answer: str
    citations: list[Citation]
    sub_questions: list[str]
    grounding_score: float
    passed_critic: bool
    iterations: int
    latency_ms: float
    trace: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class AgenticRAG:
    def __init__(self, settings: Optional[Settings] = None, llm: Optional[LLM] = None):
        self.settings = settings or Settings.from_env()
        s = self.settings
        self.llm = llm or build_llm(s.llm_provider, s.llm_model, s.temperature, s.max_tokens)
        self.retriever: Optional[HybridRetriever] = None

    # ---- indexing ----------------------------------------------------
    def ingest(self, path: str | Path, save: bool = True) -> int:
        s = self.settings
        docs = load_documents(path)
        chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
        self.retriever = HybridRetriever(s.embedding_dim, s.rrf_k, s.mmr_lambda).index(chunks)
        if save:
            self.retriever.save(s.index_dir)
        return len(chunks)

    def load_index(self) -> None:
        self.retriever = HybridRetriever.load(self.settings.index_dir)

    # ---- question answering -----------------------------------------
    def ask(self, question: str) -> RAGResponse:
        if self.retriever is None:
            raise RuntimeError("No index loaded. Call ingest() or load_index() first.")
        s = self.settings
        start = time.perf_counter()
        trace: list[dict] = []

        planner = PlannerAgent(self.llm)
        researcher = ResearcherAgent(self.retriever, s.top_k)
        writer = WriterAgent(self.llm)
        critic = CriticAgent(self.llm, s.grounding_threshold)

        sub_questions = planner.run(question)
        trace.append({"agent": "planner", "sub_questions": sub_questions})

        queries = list(sub_questions)
        best: Optional[tuple] = None
        iteration = 0
        while True:
            iteration += 1
            evidence = researcher.run(queries)
            trace.append({"agent": "researcher", "iteration": iteration, "queries": queries,
                          "retrieved": [f"{h.chunk.source}#{h.chunk.position}" for h in evidence]})

            answer = writer.run(question, evidence)
            trace.append({"agent": "writer", "iteration": iteration, "answer": answer})

            critique = critic.run(question, answer, evidence)
            trace.append({"agent": "critic", "iteration": iteration, "passed": critique.passed,
                          "grounding_score": critique.grounding_score, "reason": critique.reason})

            if best is None or critique.grounding_score > best[2].grounding_score:
                best = (answer, evidence, critique)
            if critique.passed or iteration > s.max_iterations:
                break

            new_query = critic.rewrite_query(question, critique.reason)
            queries = list(dict.fromkeys(queries + [new_query]))
            trace.append({"agent": "critic", "action": "rewrite_query", "new_query": new_query})

        answer, evidence, critique = best
        return RAGResponse(
            question=question,
            answer=answer,
            citations=_citations(evidence),
            sub_questions=sub_questions,
            grounding_score=critique.grounding_score,
            passed_critic=critique.passed,
            iterations=iteration,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            trace=trace,
        )


def _citations(evidence: list[SearchResult]) -> list[Citation]:
    return [Citation(i, h.chunk.source, h.chunk.text, round(h.score, 4)) for i, h in enumerate(evidence, 1)]
