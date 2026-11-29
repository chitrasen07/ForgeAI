from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from forge.config import Settings
from forge.evaluation import (
    classify_failure,
    extract_eval_cases,
    fact_supported,
    score_answer,
    summarize,
)
from forge.intake import apply_groundability, assess_groundability
from forge.llm import Usage
from forge.optimizer import apply_targeted_fix, optimization_loop
from forge.reporting import build_scorecard, render_report
from forge.retrieval import load_folder
from forge.schemas import (
    AgentAnswer,
    AgentDefinition,
    Citation,
    DimensionScores,
    EvalCase,
    EvalResult,
    Requirements,
)
from demos.synthesize import build_all


ROOT = Path(__file__).resolve().parents[1]


def test_demo_corpora_support_the_eval_quota() -> None:
    build_all()
    notes = []
    for name, minimum_tool in (("hr", False), ("procurement", True)):
        documents = load_folder(ROOT / "demos" / name / "docs")
        brief = (ROOT / "demos" / name / "brief.txt").read_text(encoding="utf-8")
        eval_set = extract_eval_cases(documents, target=24, context_text=brief)
        counts = eval_set.distribution
        assert sum(counts.values()) >= 20, eval_set.notes
        assert counts.get("answerable", 0) >= 12, eval_set.notes
        assert counts.get("out_of_scope", 0) >= 5
        assert counts.get("ambiguous", 0) >= 4, eval_set.notes
        assert counts.get("cross_document", 0) >= 3
        held = [case for case in eval_set.cases if case.split == "held_out"]
        optimize = [case for case in eval_set.cases if case.split == "optimize"]
        assert held and optimize
        assert {case.case_id for case in held}.isdisjoint({case.case_id for case in optimize})
        texts = {document.name: document.text for document in documents}
        questions = set()
        for case in eval_set.cases:
            assert case.question not in questions
            questions.add(case.question)
            for evidence in case.supporting_evidence:
                assert any(evidence in text for text in texts.values()), evidence
            for fact in case.expected_key_facts:
                assert any(fact in text for text in texts.values()), fact
            if case.category == "cross_document":
                assert len(case.expected_source_documents) >= 2
            if case.category == "out_of_scope":
                assert case.expected_refusal and not case.supporting_evidence
        if minimum_tool:
            assert any(case.expected_tool == "calculator" for case in eval_set.cases)
        notes.append(eval_set.notes)
    assert notes is not None


def test_score_requires_real_citation_and_classifies_misses() -> None:
    case = EvalCase(
        case_id="EV-001",
        question="How many days of annual leave are provided?",
        category="answerable",
        expected_key_facts=["18 days of annual leave"],
        expected_source_documents=["leave.pdf"],
        supporting_evidence=["Employees receive 18 days of annual leave each leave year."],
        expected_answer_behavior="Cite the leave figure.",
        expected_refusal=False,
    )
    documents = {"leave.pdf": "Employees receive 18 days of annual leave each leave year."}
    good = AgentAnswer(
        answer="Employees receive 18 days of annual leave each leave year.",
        citations=[Citation(document="leave.pdf", page=1, quote="18 days of annual leave")],
        refused=False,
    )
    scores = score_answer(
        case,
        good,
        documents=documents,
        retrieved_text=documents["leave.pdf"],
        tool_calls=[],
    )
    assert scores.passed
    assert fact_supported("18 days of annual leave", good.answer)
    from forge.evaluation import _key_span

    row = (
        "SKU PMP-810 is Bilge pump assembly in category Pumps with unit price 1250 USD "
        "from supplier SUP-01, lead time 21 days, minimum order quantity 1."
    )
    assert _key_span(row, "What is the lead time for the Bilge pump assembly?") == "21 days"
    assert _key_span(row, "What is the unit price?") == "1250 USD"
    assert fact_supported("09:00 to 17:30", "The workday starts at 09:00 and ends at 17:30.")
    assert fact_supported("1200 USD for learning each year", "The learning allowance is $1,200 per year.")
    assert not fact_supported("09:00 to 17:30", "The office opens at 09:00.")
    missed = score_answer(
        case,
        AgentAnswer(answer="I do not know.", refused=True, refusal_reason="missing"),
        documents=documents,
        retrieved_text="",
        tool_calls=[],
    )
    assert not missed.passed
    assert missed.failure_category == "retrieval_miss"
    refused_despite_evidence = classify_failure(
        case,
        refused=True,
        answer="I will not answer.",
        retrieved_text="Employees receive 18 days of annual leave each leave year.",
        grounded=1,
    )
    assert refused_despite_evidence == "wrong_refusal"
    retrieval = classify_failure(
        case,
        refused=False,
        answer="The policy does not say.",
        retrieved_text="Unrelated cafeteria text.",
        grounded=1,
    )
    assert retrieval == "retrieval_miss"


def test_pass_rate_ignores_cases_that_did_not_execute() -> None:
    def result(case_id: str, passed: bool, error: str | None = None) -> EvalResult:
        scores = None
        if error is None:
            scores = DimensionScores(
                factual_correctness=1 if passed else 0,
                groundedness=1,
                citation_accuracy=1,
                refusal_correctness=1,
                output_contract=1,
                tool_correctness=1,
                overall=1 if passed else 0,
                passed=passed,
            )
        return EvalResult(
            case_id=case_id,
            question="q",
            category="answerable",
            scores=scores,
            passed=passed,
            error=error,
        )

    rate, overall, executed, errors = summarize(
        [result("a", True), result("b", False), result("c", False, error="provider timeout")]
    )
    assert executed == 2 and errors == 1
    assert rate == pytest.approx(0.5)
    assert overall == pytest.approx(0.5)


def test_targeted_fixes_and_iteration_cap() -> None:
    definition = _definition()
    patched, changes, rebuild = apply_targeted_fix(definition, "retrieval_miss", ["EV-1"])
    assert patched.top_k == definition.top_k + 2
    assert patched.system_prompt == definition.system_prompt
    assert changes and rebuild is False
    prompt_fix, prompt_changes, _ = apply_targeted_fix(definition, "prompt_defect", ["EV-2"])
    assert prompt_fix.system_prompt.startswith(definition.system_prompt)
    assert "Optimizer adjustment" in prompt_fix.system_prompt
    assert prompt_fix.top_k == definition.top_k
    assert prompt_changes[0].parameter == "system_prompt"
    hallucination, _, _ = apply_targeted_fix(definition, "hallucination", ["EV-3"])
    assert "Every number" in hallucination.system_prompt
    refusal, _, _ = apply_targeted_fix(definition, "wrong_refusal", ["EV-4"])
    assert "Do not refuse" in refusal.system_prompt

    settings = _settings()
    calls = {"count": 0}

    async def evaluate(_definition, cases):
        calls["count"] += 1
        passed = calls["count"] - 1
        results = []
        for index, case in enumerate(cases):
            ok = index < passed
            results.append(_scored(case.case_id, ok, None if ok else "retrieval_miss"))
        return results

    cases = [_tiny_case(f"EV-{index}") for index in range(4)]
    outcome = asyncio.run(optimization_loop(definition, cases, evaluate, settings, Usage()))
    assert calls["count"] == 4
    assert len(outcome.logs) == 3
    assert outcome.stopped_reason == "max_iterations"
    assert outcome.pass_rate == pytest.approx(0.75)


def test_stops_on_budget_no_improvement_and_target() -> None:
    settings = _settings()
    definition = _definition()
    cases = [_tiny_case("EV-1"), _tiny_case("EV-2")]

    async def flat(_definition, eval_cases):
        return [_scored(case.case_id, False, "prompt_defect") for case in eval_cases]

    usage = Usage()
    usage.prompt_tokens = settings.max_tokens_per_run
    budget = asyncio.run(optimization_loop(definition, cases, flat, settings, usage))
    assert budget.stopped_reason == "budget_exhausted"
    assert budget.logs == []

    calls = {"count": 0}

    async def no_gain(_definition, eval_cases):
        calls["count"] += 1
        return [_scored(case.case_id, False, "prompt_defect") for case in eval_cases]

    stalled = asyncio.run(optimization_loop(definition, cases, no_gain, settings, Usage()))
    assert calls["count"] == 2
    assert stalled.stopped_reason == "no_improvement"
    assert stalled.definition.system_prompt == definition.system_prompt
    assert stalled.logs[0].kept is False

    async def perfect(_definition, eval_cases):
        return [_scored(case.case_id, True, None) for case in eval_cases]

    reached = asyncio.run(optimization_loop(definition, cases, perfect, _settings(target=0.5), Usage()))
    assert reached.stopped_reason == "target_reached"
    assert reached.pass_rate == pytest.approx(1.0)


def test_optimizer_does_not_change_expectations() -> None:
    cases = [_tiny_case("EV-1")]
    before = [case.model_dump() for case in cases]

    async def evaluate(_definition, eval_cases):
        return [_scored(case.case_id, False, "hallucination") for case in eval_cases]

    asyncio.run(optimization_loop(_definition(), cases, evaluate, _settings(), Usage()))
    assert [case.model_dump() for case in cases] == before


def test_honest_report_does_not_invent_success() -> None:
    requirements = Requirements(
        agent_objective="Answer lending questions.",
        target_audience="Members",
        scope=["Loans"],
        tone="plain",
        must_answer_topics=["loan period"],
        must_refuse_topics=["employment policies"],
        required_capabilities=[],
        document_inventory=[],
        brief="library",
        knowledge_limitations=["Visa advice is not in the documents."],
    )
    scorecard = build_scorecard(
        agent_name="Library",
        provider="groq",
        generator_model="openai/gpt-oss-20b",
        judge_model="openai/gpt-oss-120b",
        requirements=requirements,
        tools=[],
        baseline=None,
        final=None,
        held_out=None,
        logs=[],
        tokens={"total_tokens": 0, "calls": 0},
        latency_seconds=0.2,
        stopped_reason="failed: provider unavailable",
        target_pass_rate=0.9,
        mocked=False,
    )
    report = render_report(scorecard)
    assert "did not complete" in report.lower() or "not executed" in report.lower()
    assert "100%" not in report
    assert "provider unavailable" in report
    mocked = build_scorecard(
        agent_name="Library",
        provider="fake",
        generator_model="fake",
        judge_model="fake",
        requirements=requirements,
        tools=[],
        baseline=None,
        final=None,
        held_out=None,
        logs=[],
        tokens={},
        latency_seconds=0,
        stopped_reason="test",
        target_pass_rate=0.9,
        mocked=True,
    )
    assert "NOT A DEMONSTRATION RESULT" in render_report(mocked)


def test_semantic_groundability_accepts_a_paraphrase() -> None:
    from forge.retrieval import SentenceTransformerEmbedder

    documents = load_folder(ROOT / "tests" / "fixtures" / "library" / "docs")
    requirements = Requirements(
        agent_objective="Answer lending questions.",
        target_audience="Members",
        scope=["lending rules"],
        tone="plain",
        must_answer_topics=["borrowing limits", "reservation pickup deadlines", "weather forecast"],
        must_refuse_topics=["employment policies"],
        required_capabilities=[],
        document_inventory=[],
        brief="Answer questions about borrowing limits and reservation pickup deadlines.",
    )
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    grounded = apply_groundability(requirements, assess_groundability(requirements, documents, embedder))
    statuses = {item.requirement: item.status for item in grounded.groundability}
    assert statuses["borrowing limits"] == "supported"
    assert statuses["reservation pickup deadlines"] == "supported"
    assert statuses["weather forecast"] == "unsupported"
    assert "borrowing limits" not in grounded.must_refuse_topics
    assert "reservation pickup deadlines" not in grounded.must_refuse_topics
    assert any("weather forecast" in item for item in grounded.knowledge_limitations)


def test_a_fact_only_in_a_citation_does_not_count() -> None:
    from forge.llm import _coerce

    documents = {"policy.pdf": "Documented approval is required when the order total is above 500 USD for a purchase order."}
    raw = {
        "answer": "Yes, documented approval is required for that purchase order.",
        "citations": [{"source": "notes.pdf", "quote": documents["policy.pdf"]}],
        "refused": False,
    }
    answer = AgentAnswer.model_validate(_coerce(raw, AgentAnswer))
    assert answer.citations[0].document == "notes.pdf"
    case = EvalCase(
        case_id="EV-001",
        question="Do we need documented approval for a purchase order of 600 USD?",
        category="answerable",
        expected_key_facts=["500 USD"],
        expected_source_documents=["policy.pdf"],
        supporting_evidence=[documents["policy.pdf"]],
        expected_answer_behavior="State that approval is required above 500 USD.",
        expected_refusal=False,
    )
    from forge.runner import _guard

    class Definition:
        system_prompt = "Answer from documents."

    repaired = _guard(answer, Definition(), documents)
    assert repaired.citations[0].document == "policy.pdf"
    scores = score_answer(case, repaired, documents=documents, retrieved_text=documents["policy.pdf"], tool_calls=[])
    assert scores.deterministic["fact_coverage"] == 0.0
    assert scores.citation_accuracy == 1.0
    assert not scores.passed
    invented = AgentAnswer(
        answer="Yes, documented approval is required.",
        citations=[Citation(document="policy.pdf", quote="approval is required above 999 USD")],
        refused=False,
    )
    rejected = score_answer(case, invented, documents=documents, retrieved_text=documents["policy.pdf"], tool_calls=[])
    assert rejected.deterministic["fact_coverage"] == 0.0
    assert not rejected.passed


def test_day_rate_is_calculated_and_cited() -> None:
    from forge.runner import _execute, direct_tool_answer, plan_rate_calculation

    text = (ROOT / "tests" / "fixtures" / "library" / "docs" / "lending.txt").read_text(encoding="utf-8")
    question = "If a member returns a book 3 days late, how much will they be fined?"
    planned = plan_rate_calculation(question, ["calculator"], text)
    assert planned == [{"name": "calculator", "arguments": {"expression": "3 * 0.25"}}]
    executed = _execute(planned[0], [])
    answer = direct_tool_answer(question, [executed], {"lending.txt": text})
    assert answer is not None
    assert "0.25" in answer.answer and "0.75" in answer.answer
    case = EvalCase(
        case_id="EV-008",
        question=question,
        category="answerable",
        expected_key_facts=["0.25 USD"],
        expected_source_documents=["lending.txt"],
        supporting_evidence=["A late fine of 0.25 USD is charged for each overdue day."],
        expected_answer_behavior="Calculate the fine and cite the rate.",
        expected_refusal=False,
        expected_tool="calculator",
    )
    scores = score_answer(
        case,
        answer,
        documents={"lending.txt": text},
        retrieved_text=text,
        tool_calls=[executed],
    )
    assert scores.passed


def test_library_domain_is_not_hardcoded() -> None:
    documents = load_folder(ROOT / "tests" / "fixtures" / "library" / "docs")
    brief = (ROOT / "tests" / "fixtures" / "library" / "brief.txt").read_text(encoding="utf-8")
    requirements = Requirements(
        agent_objective=brief,
        target_audience="Library members",
        scope=["loan period", "fines"],
        tone="plain",
        must_answer_topics=["loan period", "fines", "weather forecast"],
        must_refuse_topics=["employment policies"],
        required_capabilities=["answer lending questions", "weather forecast"],
        document_inventory=[],
        brief=brief,
    )
    from forge.intake import inventory_from

    requirements.document_inventory = inventory_from(documents)
    grounded = apply_groundability(requirements, assess_groundability(requirements, documents))
    statuses = {item.requirement: item.status for item in grounded.groundability}
    assert statuses["loan period"] == "supported"
    assert statuses["weather forecast"] == "unsupported"
    assert any("weather forecast" in item for item in grounded.knowledge_limitations)
    from forge.tools import select_tools

    assert select_tools(grounded) == ["weather"]
    eval_set = extract_eval_cases(documents, target=24, context_text=brief)
    assert eval_set.distribution.get("cross_document", 0) == 0
    assert any("single document" in note for note in eval_set.notes)
    assert any(case.category == "answerable" and "21" not in case.question for case in eval_set.cases)
    assert all(
        not case.expected_source_documents or case.expected_source_documents == ["lending.txt"]
        for case in eval_set.cases
        if case.category != "out_of_scope"
    )
    from forge.generator import fallback_prompt

    prompt = fallback_prompt(grounded, grounded.knowledge_limitations)
    assert "loan" in prompt.lower()
    assert "northwind" not in prompt.lower()
    assert "impeller" not in prompt.lower()


def _definition() -> AgentDefinition:
    return AgentDefinition(
        name="Test Agent",
        description="Answers from documents.",
        system_prompt="Answer only from excerpts.",
        chunk_size=800,
        chunk_overlap=100,
        retrieval_strategy="hybrid",
        top_k=4,
        similarity_threshold=0.35,
        tools=[],
        output_schema={},
        refusal_policy="Refuse unsupported questions.",
        model="test-model",
        embedding_model="hash-v1",
    )


def _settings(target: float = 0.9) -> Settings:
    return Settings(
        llm_provider="groq",
        groq_api_key="",
        generator_model="test-generator",
        judge_model="test-judge",
        ollama_base_url="http://localhost:11434",
        embedding_model="hash-v1",
        max_iterations=3,
        eval_cases=24,
        max_concurrency=2,
        target_pass_rate=target,
        max_tokens_per_run=1000,
        cache_dir=Path(".cache"),
        fallback_models=[],
    )


def _tiny_case(case_id: str) -> EvalCase:
    return EvalCase(
        case_id=case_id,
        question="What is the documented figure?",
        category="answerable",
        expected_key_facts=["9 days"],
        expected_source_documents=["alpha.txt"],
        supporting_evidence=["The policy grants 9 days."],
        expected_answer_behavior="Cite the figure.",
        expected_refusal=False,
        split="optimize",
    )


def _scored(case_id: str, passed: bool, failure: str | None) -> EvalResult:
    scores = DimensionScores(
        factual_correctness=1 if passed else 0,
        groundedness=1 if passed else 0,
        citation_accuracy=1 if passed else 0,
        refusal_correctness=1 if passed else 0,
        output_contract=1,
        tool_correctness=1,
        overall=1 if passed else 0,
        passed=passed,
        failure_category=failure,
    )
    return EvalResult(
        case_id=case_id,
        question="q",
        category="answerable",
        scores=scores,
        passed=passed,
        failure_category=failure,
    )
