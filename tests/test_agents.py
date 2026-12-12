from agentic_rag.agents import CriticAgent, PlannerAgent
from agentic_rag.evaluation import evaluate
from agentic_rag.llm import OfflineLLM, build_llm, parse_json

from conftest import ROOT


def test_planner_splits_compound_question():
    subs = PlannerAgent(OfflineLLM()).run("What is BM25 and how does MMR work?")
    assert len(subs) == 2


def test_parse_json_handles_code_fences():
    assert parse_json('```json\n{"a": 1}\n```', {}) == {"a": 1}
    assert parse_json("no json here", {"x": 0}) == {"x": 0}


def test_unknown_provider_raises():
    import pytest

    with pytest.raises(ValueError):
        build_llm("magic")


def test_answer_has_citations_and_passes_critic(rag):
    resp = rag.ask("What is the Model Context Protocol?")
    assert "[" in resp.answer and resp.citations
    assert resp.passed_critic and resp.grounding_score >= 0.5
    assert [t["agent"] for t in resp.trace][:3] == ["planner", "researcher", "writer"]


def test_critic_flags_hallucination(rag):
    evidence = rag.retriever.search("BM25 keyword search", k=3)
    fake = "BM25 was invented on the planet Mars by penguin astronauts [1]."
    score, unsupported = CriticAgent.grounding(fake, evidence)
    assert score == 0.0 and unsupported


def test_out_of_scope_question_triggers_self_correction(rag):
    resp = rag.ask("Who won the cricket world cup in 1983?")
    assert resp.iterations > 1  # critic rejected and the loop retried


def test_evaluation_metrics(rag):
    report = evaluate(rag, ROOT / "eval" / "eval_set.json")
    assert report["hit_rate"] >= 0.9
    assert report["mrr"] >= 0.8
