"""The four agents. Each one is a small, single-responsibility class."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentic_rag.agents import prompts as P
from agentic_rag.ingest import split_sentences
from agentic_rag.llm import LLM, parse_json
from agentic_rag.retrieval import HybridRetriever, SearchResult
from agentic_rag.text import tokenize


class PlannerAgent:
    """Decomposes a complex question into focused sub-questions."""

    def __init__(self, llm: LLM, max_sub_questions: int = 4):
        self.llm, self.max_sub = llm, max_sub_questions

    def run(self, question: str) -> list[str]:
        reply = self.llm.complete(P.PLANNER_SYSTEM, P.PLANNER_PROMPT.format(question=question), task="plan")
        subs = parse_json(reply, {"sub_questions": [question]}).get("sub_questions") or [question]
        subs = [s.strip() for s in subs if isinstance(s, str) and s.strip()]
        return subs[: self.max_sub] or [question]


class ResearcherAgent:
    """Runs hybrid retrieval for every query and merges the evidence (deduplicated)."""

    def __init__(self, retriever: HybridRetriever, top_k: int = 5):
        self.retriever, self.top_k = retriever, top_k

    def run(self, queries: list[str]) -> list[SearchResult]:
        merged: dict[str, SearchResult] = {}
        for q in queries:
            for hit in self.retriever.search(q, k=self.top_k):
                prev = merged.get(hit.chunk.id)
                if prev is None or hit.score > prev.score:
                    merged[hit.chunk.id] = hit
        ranked = sorted(merged.values(), key=lambda h: h.score, reverse=True)
        return ranked[: self.top_k + 2 * (len(queries) - 1)]


def format_context(evidence: list[SearchResult]) -> str:
    return "\n\n".join(f"[{i}] (source: {h.chunk.source})\n{h.chunk.text}" for i, h in enumerate(evidence, 1))


class WriterAgent:
    """Writes a grounded answer with inline [n] citations."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def run(self, question: str, evidence: list[SearchResult]) -> str:
        if not evidence:
            return "I could not find this in the provided documents."
        prompt = P.WRITER_PROMPT.format(context=format_context(evidence), question=question)
        return self.llm.complete(P.WRITER_SYSTEM, prompt, task="answer").strip()


@dataclass
class Critique:
    passed: bool
    grounding_score: float
    reason: str
    unsupported: list[str]


class CriticAgent:
    """Detects hallucinations.

    Two signals are combined:
      1. a numeric *grounding score*: the share of answer sentences whose content
         words are mostly found in the passages they cite;
      2. an LLM-as-judge verdict (skipped by the offline model).
    """

    def __init__(self, llm: LLM, threshold: float = 0.5):
        self.llm, self.threshold = llm, threshold

    @staticmethod
    def grounding(answer: str, evidence: list[SearchResult]) -> tuple[float, list[str]]:
        sentences = [s for s in split_sentences(answer) if len(tokenize(s)) >= 3]
        if not sentences:
            return 0.0, []
        unsupported = []
        for sent in sentences:
            cited = [int(n) for n in re.findall(r"\[(\d+)\]", sent) if 0 < int(n) <= len(evidence)]
            terms = set(tokenize(re.sub(r"\[\d+\]", "", sent)))
            pool = cited or range(1, len(evidence) + 1)
            support = max(
                (len(terms & set(tokenize(evidence[n - 1].chunk.text))) / (len(terms) or 1) for n in pool),
                default=0.0,
            )
            if not cited or support < 0.6:
                unsupported.append(sent)
        return 1 - len(unsupported) / len(sentences), unsupported

    def run(self, question: str, answer: str, evidence: list[SearchResult]) -> Critique:
        if "could not find" in answer.lower():
            return Critique(False, 0.0, "No answer found in the retrieved evidence", [])
        score, unsupported = self.grounding(answer, evidence)
        prompt = P.CRITIC_PROMPT.format(context=format_context(evidence), question=question, answer=answer)
        verdict = parse_json(self.llm.complete(P.CRITIC_SYSTEM, prompt, task="critique"), {"verdict": "defer"})
        judged = verdict.get("verdict", "defer")
        passed = score >= self.threshold and judged != "fail"
        reason = verdict.get("reason") or f"grounding score {score:.2f}"
        if judged == "fail" and verdict.get("missing"):
            reason += f" | missing: {verdict['missing']}"
        return Critique(passed, round(score, 3), reason, unsupported)

    def rewrite_query(self, question: str, feedback: str) -> str:
        reply = self.llm.complete(
            P.REWRITE_SYSTEM, P.REWRITE_PROMPT.format(question=question, feedback=feedback), task="rewrite"
        )
        return reply.strip().strip('"') or question
