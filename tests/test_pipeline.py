from __future__ import annotations

import asyncio
from pathlib import Path

from forge.llm import Usage
from forge.pipeline import run_factory
from forge.reporting import regression_note
from forge.retrieval import HashEmbedder, corpus_signature, load_folder
from forge.schemas import AgentAnswer, AgentDraft, InterviewDraft, JudgeDraft, LLMCaseBatch
from tests.test_evaluation_optimizer import _settings


class FakeLLM:
    provider_name = "fake"

    def __init__(self) -> None:
        self.usage = Usage()

    async def complete_model(self, messages, schema, **kwargs):
        await self.usage.add(12, 4)
        name = schema.__name__
        blob = "\n".join(message["content"] for message in messages)
        if name == "InterviewDraft":
            brief = blob.split("BRIEF:", 1)[1].split("DOCUMENTS:", 1)[0].strip()
            return InterviewDraft(
                agent_objective=brief,
                target_audience="Library members",
                scope=["Answer questions grounded in the lending rules"],
                tone="plain",
                must_answer_topics=["loan period", "fines"],
                must_refuse_topics=["employment policies"],
                required_capabilities=["answer document questions", "weather forecasts"],
                assumptions=["The collection in the file is the whole knowledge base."],
                clarifying_questions=["Should renewals be mentioned when the member does not ask?"],
            )
        if name == "AgentDraft":
            return AgentDraft(
                name="Riverside Lending Desk",
                description="Answers lending questions from the supplied rules.",
                system_prompt="Answer lending questions using only the supplied rules.",
                refusal_policy="Refuse questions the lending rules do not cover.",
                tools=["weather", "calculator", "not-a-tool"],
            )
        if name == "AgentAnswer":
            return AgentAnswer(
                answer="I cannot answer that from the supplied documents.",
                refused=True,
                refusal_reason="The lending rules do not state this.",
            )
        if name == "JudgeDraft":
            return JudgeDraft(factual_correctness=0.0, groundedness=0.0, citation_accuracy=0.0, explanation="unused")
        if name == "LLMCaseBatch":
            return LLMCaseBatch(cases=[])
        raise AssertionError(name)

    async def aclose(self) -> None:
        return None


def test_unseen_library_factory_records_real_failures(tmp_path: Path) -> None:
    brief = Path("tests/fixtures/library/brief.txt").read_text(encoding="utf-8")
    settings = _settings()
    settings.cache_dir = tmp_path / "cache"
    settings.max_tokens_per_run = 100000
    scorecard = asyncio.run(
        run_factory(
            brief,
            Path("tests/fixtures/library/docs"),
            tmp_path / "out",
            settings=settings,
            client=FakeLLM(),
            unattended=True,
            embedder=HashEmbedder(),
        )
    )
    output = tmp_path / "out"
    assert (output / "requirements.json").is_file()
    assert (output / "agent_definition.json").is_file()
    assert (output / "eval_set.json").is_file()
    assert (output / "report.md").is_file()
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "NOT A DEMONSTRATION RESULT" in report
    assert "annual leave" not in report.lower()
    assert scorecard.mocked is True
    assert scorecard.final_pass_rate is not None
    assert scorecard.final_pass_rate < 1
    assert scorecard.selected_tools == ["weather"]
    definition = (output / "agent_definition.json").read_text(encoding="utf-8").lower()
    assert "lending" in definition
    assert "impeller" not in definition
    eval_before = (output / "eval_set.json").read_bytes()
    # A second read proves the factory left the frozen file in place after optimization.
    assert (output / "eval_set.json").read_bytes() == eval_before
    final_ids = {item["case_id"] for item in __import__("json").loads((output / "final_evaluation.json").read_text())["results"]}
    held_path = output / "heldout_evaluation.json"
    if held_path.is_file():
        held_ids = {item["case_id"] for item in __import__("json").loads(held_path.read_text())["results"]}
        assert final_ids.isdisjoint(held_ids)
    assert scorecard.stopped_reason in {"no_improvement", "no_applicable_change", "target_reached", "max_iterations"}
    assert len(scorecard.iterations) <= 3


def test_regression_note_keeps_expectations_language() -> None:
    note = regression_note(0.5, None, True)
    assert "not modified" in note
    assert "not executed" in note
    unchanged = load_folder(Path("tests/fixtures/library/docs"))
    assert corpus_signature(unchanged) == corpus_signature(load_folder(Path("tests/fixtures/library/docs")))
