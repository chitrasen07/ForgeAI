from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from forge.schemas import EvalResult, EvalRun, IterationLog, Requirements, Scorecard


def build_scorecard(
    *,
    agent_name: str,
    provider: str,
    generator_model: str,
    judge_model: str,
    requirements: Requirements | None,
    tools: list[str],
    baseline: EvalRun | None,
    final: EvalRun | None,
    held_out: EvalRun | None,
    logs: list[IterationLog],
    tokens: dict[str, int],
    latency_seconds: float,
    stopped_reason: str,
    target_pass_rate: float,
    mocked: bool,
    eval_notes: list[str] | None = None,
) -> Scorecard:
    final_results = final.results if final else []
    held_results = held_out.results if held_out else []
    combined = [*final_results, *held_results]
    passed = [result.case_id for result in combined if result.error is None and result.passed]
    failed = [
        {
            "case_id": result.case_id,
            "category": result.category,
            "failure_category": result.failure_category,
            "reason": result.explanation,
            "question": result.question,
        }
        for result in combined
        if result.error is None and not result.passed
    ]
    errors = [
        {"case_id": result.case_id, "error": result.error}
        for result in combined
        if result.error
    ]
    unsupported = []
    limitations = list(eval_notes or [])
    if requirements:
        unsupported = [
            item.requirement
            for item in requirements.groundability
            if item.status == "unsupported"
        ]
        limitations.extend(requirements.knowledge_limitations)
    category_performance = _category_performance(final_results, held_results)
    recommendations = _recommendations(
        final.pass_rate if final else None,
        held_out.pass_rate if held_out else None,
        failed,
        errors,
        unsupported,
        stopped_reason,
        target_pass_rate,
        logs,
    )
    note = _honest_note(
        provider=provider,
        mocked=mocked,
        final=final,
        held_out=held_out,
        errors=errors,
        stopped_reason=stopped_reason,
        target=target_pass_rate,
    )
    return Scorecard(
        agent_name=agent_name,
        provider=provider,
        generator_model=generator_model,
        judge_model=judge_model,
        initial_pass_rate=baseline.pass_rate if baseline else None,
        final_pass_rate=final.pass_rate if final else None,
        held_out_pass_rate=held_out.pass_rate if held_out else None,
        initial_overall=baseline.overall if baseline else None,
        final_overall=final.overall if final else None,
        held_out_overall=held_out.overall if held_out else None,
        iterations=[log.model_dump(mode="json") for log in logs],
        category_performance=category_performance,
        passed_cases=passed,
        failed_cases=failed,
        execution_errors=errors,
        unsupported_requirements=unsupported,
        selected_tools=tools,
        tokens=tokens,
        latency_seconds=round(latency_seconds, 3),
        limitations=limitations,
        recommendations=recommendations,
        stopped_reason=stopped_reason,
        honest_note=note,
        mocked=mocked,
        target_pass_rate=target_pass_rate,
        eval_case_count=len(final_results) + len(held_results),
        held_out_count=len(held_results),
    )


def render_report(scorecard: Scorecard) -> str:
    def rate(value: float | None) -> str:
        return "not executed" if value is None else f"{value:.1%}"

    lines = [
        f"# {scorecard.agent_name} quality report",
        "",
        scorecard.honest_note,
        "",
        "## Scores",
        "",
        f"- Initial pass rate: {rate(scorecard.initial_pass_rate)}",
        f"- Final optimize-split pass rate: {rate(scorecard.final_pass_rate)}",
        f"- Held-out pass rate: {rate(scorecard.held_out_pass_rate)}",
        f"- Initial overall score: {rate(scorecard.initial_overall)}",
        f"- Final overall score: {rate(scorecard.final_overall)}",
        f"- Stopped because: {scorecard.stopped_reason or 'not recorded'}",
        f"- Target pass rate: {scorecard.target_pass_rate:.0%}",
        "",
        "## Optimization",
        "",
    ]
    if not scorecard.iterations:
        lines.append("No optimization iteration was kept or attempted.")
    for item in scorecard.iterations:
        lines.append(
            f"- Iteration {item['iteration']}: pass rate {rate(item.get('pass_rate_before'))} -> "
            f"{rate(item.get('pass_rate_after'))}; kept={item.get('kept')}; "
            f"tokens={item.get('tokens')}; seconds={item.get('elapsed_seconds')}"
        )
        for change in item.get("changes") or []:
            lines.append(f"  - {change.get('parameter')}: {change.get('reason')}")
    lines.extend(["", "## Category performance", ""])
    if not scorecard.category_performance:
        lines.append("No executed cases.")
    for name, stats in scorecard.category_performance.items():
        lines.append(
            f"- {name}: {stats['passed']}/{stats['executed']} passed"
            + (f", {stats['errors']} execution errors" if stats["errors"] else "")
        )
    lines.extend(["", "## Failures", ""])
    if not scorecard.failed_cases:
        lines.append("No failed executed cases.")
    for failure in scorecard.failed_cases:
        lines.append(
            f"- {failure['case_id']} ({failure['category']}, {failure.get('failure_category')}): "
            f"{failure.get('reason')}"
        )
    lines.extend(["", "## Execution errors", ""])
    if not scorecard.execution_errors:
        lines.append("None.")
    for error in scorecard.execution_errors:
        lines.append(f"- {error['case_id']}: {error['error']}")
    lines.extend(
        [
            "",
            "## Tools and gaps",
            "",
            f"- Selected tools: {', '.join(scorecard.selected_tools) or 'none'}",
            f"- Unsupported requirements: {'; '.join(scorecard.unsupported_requirements) or 'none recorded'}",
            "",
            "## Cost",
            "",
            f"- Tokens: {scorecard.tokens}",
            f"- Latency seconds: {scorecard.latency_seconds}",
            "",
            "## Limitations",
            "",
        ]
    )
    for item in scorecard.limitations or ["None recorded."]:
        lines.append(f"- {item}")
    lines.extend(["", "## Recommended improvements", ""])
    for item in scorecard.recommendations:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def write_scorecard(output_dir: Path, scorecard: Scorecard) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scorecard_path = output_dir / "scorecard.json"
    report_path = output_dir / "report.md"
    scorecard_path.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
    report_path.write_text(render_report(scorecard), encoding="utf-8")
    return scorecard_path, report_path


def make_run(label: str, results: list[EvalResult]) -> EvalRun:
    from forge.evaluation import summarize

    rate, overall, executed, errors = summarize(results)
    return EvalRun(
        label=label,
        pass_rate=rate,
        overall=overall,
        executed=executed,
        errors=errors,
        results=results,
    )


def regression_note(old_rate: float | None, new_rate: float | None, documents_changed: bool) -> str:
    change = "Source documents changed and the index was rebuilt." if documents_changed else "Source documents were unchanged."
    return (
        f"{change} Evaluation expectations were not modified. "
        f"Previous pass rate: {'not executed' if old_rate is None else f'{old_rate:.1%}'} . "
        f"Regression pass rate: {'not executed' if new_rate is None else f'{new_rate:.1%}'}."
    )


def _category_performance(final_results: list[EvalResult], held_results: list[EvalResult]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "executed": 0, "errors": 0})
    for result in [*final_results, *held_results]:
        bucket = stats[result.category]
        if result.error:
            bucket["errors"] += 1
            continue
        bucket["executed"] += 1
        if result.passed:
            bucket["passed"] += 1
    return dict(stats)


def _recommendations(
    final_rate,
    held_rate,
    failed,
    errors,
    unsupported,
    stopped_reason,
    target,
    logs,
) -> list[str]:
    notes = []
    if errors and final_rate is None and held_rate is None:
        notes.append("Rerun after the model provider is reachable. Do not treat this run as a quality score.")
    if stopped_reason == "budget_exhausted":
        notes.append("Raise MAX_TOKENS_PER_RUN or lower EVAL_CASES if optimization stopped on the token budget.")
    remaining = {item.get("failure_category") for item in failed}
    if "retrieval_miss" in remaining:
        notes.append("Review chunk size and the embedding model; some supported facts were still not retrieved.")
    if "hallucination" in remaining:
        notes.append("Keep citation quotes mandatory. Remaining answers introduced facts that were not in the excerpts.")
    if "wrong_refusal" in remaining:
        notes.append("Review the refusal boundary. Some supported questions were refused, or an out-of-scope question was answered.")
    if "prompt_defect" in remaining:
        notes.append("Clarify ambiguous questions in the system prompt so every applicable documented option is listed.")
    if unsupported:
        notes.append("Unsupported requirements are limitations. Add source documents before expecting the agent to answer them.")
    if final_rate is not None and final_rate >= target and not errors:
        if held_rate is not None and held_rate >= target:
            notes.append(
                "The configured target was met on the optimize split and the held-out split. "
                "Re-run when the documents change."
            )
        elif held_rate is not None:
            notes.append(
                "The optimize split met the configured target. "
                "The held-out pass rate is below the target, so unseen cases still need review."
            )
        else:
            notes.append("The optimize split met the configured target. Held-out cases were not executed.")
    if not notes:
        notes.append("Inspect the remaining failed cases before relying on the agent.")
    if not logs and stopped_reason == "no_applicable_change":
        notes.append("The optimizer had no remaining targeted change for the dominant failure.")
    return notes


def _honest_note(*, provider, mocked, final, held_out, errors, stopped_reason, target) -> str:
    if mocked or provider == "fake":
        return (
            "MOCKED RUN — NOT A DEMONSTRATION RESULT. "
            "Scores below were produced by an explicit test double, not by a model provider."
        )
    if final is None or final.executed == 0:
        return (
            "Evaluation did not complete. No pass rate is reported. "
            f"Stop reason: {stopped_reason or 'the model provider did not return executable results'}."
        )
    held = "Held-out cases were not executed." if held_out is None or held_out.executed == 0 else (
        f"Held-out pass rate is {held_out.pass_rate:.1%} on {held_out.executed} executed cases."
    )
    error_note = f" {len(errors)} case(s) failed before scoring and are excluded from the pass rate." if errors else ""
    reached = (
        " The optimize split met the configured target."
        if final.pass_rate is not None and final.pass_rate >= target
        else " The optimize split did not meet the configured target."
    )
    return (
        f"Pass rate {final.pass_rate:.1%} is calculated from {final.executed} executed optimize-split cases. "
        f"{held}{error_note}{reached}"
    )
