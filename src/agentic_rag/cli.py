"""Command-line interface.

    agentic-rag ingest data/sample_docs
    agentic-rag ask "What is RAG and why does it reduce hallucinations?"
    agentic-rag chat
"""

from __future__ import annotations

import argparse
import json
import sys

from agentic_rag.config import Settings
from agentic_rag.pipeline import AgenticRAG, RAGResponse


def _print(resp: RAGResponse, show_trace: bool) -> None:
    print("\n" + "=" * 70)
    print(f"Q: {resp.question}")
    print("=" * 70)
    print(resp.answer)
    print("\nSources:")
    for c in resp.citations:
        print(f"  [{c.number}] {c.source}  (score {c.score})")
    status = "PASSED" if resp.passed_critic else "LOW CONFIDENCE"
    print(f"\nCritic: {status} | grounding {resp.grounding_score:.2f} | "
          f"iterations {resp.iterations} | {resp.latency_ms} ms")
    if show_trace:
        print("\nAgent trace:")
        print(json.dumps(resp.trace, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic-rag", description="Multi-agent RAG research assistant")
    parser.add_argument("--provider", help="offline | anthropic | openai | ollama")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index a folder or file of documents")
    p_ingest.add_argument("path")

    p_ask = sub.add_parser("ask", help="Ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--trace", action="store_true", help="Show every agent step")
    p_ask.add_argument("--json", action="store_true", help="Print the raw JSON response")

    sub.add_parser("chat", help="Interactive question loop")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    if args.provider:
        settings.llm_provider = args.provider
    rag = AgenticRAG(settings)

    if args.command == "ingest":
        n = rag.ingest(args.path)
        print(f"Indexed {n} chunks from '{args.path}' -> {settings.index_dir}/")
        return 0

    try:
        rag.load_index()
    except FileNotFoundError:
        print("No index found. Run: agentic-rag ingest <folder>", file=sys.stderr)
        return 1

    if args.command == "ask":
        resp = rag.ask(args.question)
        print(json.dumps(resp.to_dict(), indent=2)) if args.json else _print(resp, args.trace)
        return 0

    print(f"Agentic RAG chat ({settings.llm_provider}). Type 'exit' to quit.")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            _print(rag.ask(q), show_trace=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
