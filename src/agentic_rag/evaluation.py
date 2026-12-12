"""Offline evaluation of retrieval quality and answer grounding.

Metrics
  * Hit@k  - share of questions whose gold source appears in the top-k evidence
  * MRR    - mean reciprocal rank of the first relevant passage
  * Keyword recall - share of expected answer keywords present in the answer
  * Grounding - mean critic grounding score (proxy for faithfulness / no hallucination)
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from agentic_rag.pipeline import AgenticRAG


def evaluate(rag: AgenticRAG, dataset_path: str | Path) -> dict:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    rows, hits, rr, recall, grounding = [], [], [], [], []
    for item in data:
        resp = rag.ask(item["question"])
        sources = [c.source for c in resp.citations]
        rank = next((i for i, s in enumerate(sources, 1) if s == item["source"]), None)
        hits.append(1.0 if rank else 0.0)
        rr.append(1.0 / rank if rank else 0.0)
        answer = resp.answer.lower()
        kws = item.get("keywords", [])
        recall.append(sum(k.lower() in answer for k in kws) / len(kws) if kws else 1.0)
        grounding.append(resp.grounding_score)
        rows.append({"question": item["question"], "rank": rank, "grounding": resp.grounding_score})
    return {
        "n": len(data),
        "hit_rate": round(mean(hits), 3),
        "mrr": round(mean(rr), 3),
        "keyword_recall": round(mean(recall), 3),
        "grounding": round(mean(grounding), 3),
        "per_question": rows,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate the Agentic RAG pipeline")
    parser.add_argument("--docs", default="data/sample_docs")
    parser.add_argument("--dataset", default="eval/eval_set.json")
    args = parser.parse_args()
    pipeline = AgenticRAG()
    pipeline.ingest(args.docs, save=False)
    report = evaluate(pipeline, args.dataset)
    print(json.dumps({k: v for k, v in report.items() if k != "per_question"}, indent=2))
