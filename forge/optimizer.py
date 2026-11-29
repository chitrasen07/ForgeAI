from __future__ import annotations

import time
from collections import Counter
from collections.abc import Awaitable, Callable

from forge.config import Settings
from forge.errors import BudgetExceeded
from forge.llm import Usage
from forge.schemas import AgentDefinition, ChangeRecord, EvalCase, EvalResult, IterationLog, OptimizationOutcome

PRIORITY = ["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]
PATCH_TEXT = {
    "prompt_defect": (
        "When an excerpt contains the requested fact, answer it and cite the quote. "
        "When several documented figures could apply, list each option with its citation and ask which situation applies. "
        "Do not choose one figure silently."
    ),
    "hallucination": (
        "Every number and factual claim must appear in an excerpt or a tool result. "
        "If it does not, say the documents do not state it. Do not add figures from outside the excerpts."
    ),
    "wrong_refusal": (
        "Do not refuse a question when the excerpts or tool results contain the requested fact. "
        "Refuse only when the topic is outside the supplied documents or the excerpts do not support an answer. "
        "When you refuse, say what is missing."
    ),
}

EvaluateFn = Callable[[AgentDefinition, list[EvalCase]], Awaitable[list[EvalResult]]]


def dominant_failure(results: list[EvalResult], skip: set[str] | None = None) -> str | None:
    ignored = skip or set()
    counts = Counter(
        result.failure_category
        for result in results
        if result.error is None and result.failure_category and result.failure_category not in ignored
    )
    if not counts:
        return None
    return sorted(counts, key=lambda name: (-counts[name], PRIORITY.index(name) if name in PRIORITY else 9))[0]


def failure_counts(results: list[EvalResult]) -> dict[str, int]:
    return dict(Counter(result.failure_category for result in results if result.failure_category))


def snapshot(definition: AgentDefinition) -> dict:
    return {
        "chunk_size": definition.chunk_size,
        "chunk_overlap": definition.chunk_overlap,
        "retrieval_strategy": definition.retrieval_strategy,
        "top_k": definition.top_k,
        "similarity_threshold": definition.similarity_threshold,
        "temperature": definition.temperature,
        "tools": list(definition.tools),
        "system_prompt": definition.system_prompt,
    }


def apply_targeted_fix(
    definition: AgentDefinition,
    category: str,
    case_ids: list[str],
) -> tuple[AgentDefinition, list[ChangeRecord], bool]:
    updated = definition.model_copy(deep=True)
    changes: list[ChangeRecord] = []
    rebuild = False
    if category == "retrieval_miss":
        if updated.retrieval_strategy != "hybrid":
            changes.append(
                _change(
                    "retrieval_strategy",
                    updated.retrieval_strategy,
                    "hybrid",
                    "Keyword overlap is mixed with semantic rank because relevant passages were missed.",
                    case_ids,
                )
            )
            updated.retrieval_strategy = "hybrid"
        elif updated.top_k < 8:
            new_value = min(8, updated.top_k + 2)
            changes.append(
                _change(
                    "top_k",
                    updated.top_k,
                    new_value,
                    "More passages are retrieved because the answer was absent from the previous context.",
                    case_ids,
                )
            )
            updated.top_k = new_value
        elif updated.similarity_threshold > 0.2:
            new_value = round(max(0.2, updated.similarity_threshold - 0.05), 2)
            changes.append(
                _change(
                    "similarity_threshold",
                    updated.similarity_threshold,
                    new_value,
                    "The similarity cutoff is lowered because relevant passages fell below it.",
                    case_ids,
                )
            )
            updated.similarity_threshold = new_value
        elif updated.chunk_size > 350:
            new_size = max(350, int(updated.chunk_size * 0.8))
            new_overlap = min(updated.chunk_overlap, max(40, int(new_size * 0.15)))
            changes.append(
                _change(
                    "chunk_size",
                    updated.chunk_size,
                    new_size,
                    "Shorter chunks are used so a missed fact is less likely to be buried.",
                    case_ids,
                )
            )
            changes.append(
                _change(
                    "chunk_overlap",
                    updated.chunk_overlap,
                    new_overlap,
                    "Overlap is kept proportional to the new chunk size.",
                    case_ids,
                )
            )
            updated.chunk_size = new_size
            updated.chunk_overlap = new_overlap
            rebuild = True
        return updated, changes, rebuild

    addition = PATCH_TEXT.get(category)
    if addition and addition not in updated.system_prompt:
        before = updated.system_prompt
        after = before.rstrip() + "\n\n## Optimizer adjustment\n" + addition
        updated.system_prompt = after
        changes.append(
            _change(
                "system_prompt",
                before,
                after,
                addition,
                case_ids,
            )
        )
    return updated, changes, rebuild


async def optimization_loop(
    definition: AgentDefinition,
    cases: list[EvalCase],
    evaluate_fn: EvaluateFn,
    settings: Settings,
    usage: Usage,
) -> OptimizationOutcome:
    """Baseline plus at most three targeted iterations. Held-out cases are never passed in."""
    best_definition = definition
    best_results = await evaluate_fn(definition, cases)
    baseline_results = list(best_results)
    best_rate, best_overall, _, _ = _rates(best_results)
    logs: list[IterationLog] = []
    reason = "max_iterations"
    iterations = min(3, settings.max_iterations)
    if getattr(usage, "quota_exhausted", False):
        reason = "quota_exhausted"
        iterations = 0
    for iteration in range(1, iterations + 1):
        if best_rate is not None and best_rate >= settings.target_pass_rate:
            reason = "target_reached"
            break
        if usage.total >= settings.max_tokens_per_run or getattr(usage, "quota_exhausted", False):
            reason = "quota_exhausted" if getattr(usage, "quota_exhausted", False) else "budget_exhausted"
            break
        skip: set[str] = set()
        category = dominant_failure(best_results, skip)
        changes = []
        patched = best_definition
        addressed: list[str] = []
        while category:
            addressed = [result.case_id for result in best_results if result.failure_category == category]
            patched, changes, _rebuild = apply_targeted_fix(best_definition, category, addressed)
            if changes:
                break
            skip.add(category)
            category = dominant_failure(best_results, skip)
        if category is None:
            reason = "target_reached" if not skip else "no_applicable_change"
            break
        if not changes:
            reason = "no_applicable_change"
            break
        before_tokens = usage.total
        tick = time.perf_counter()
        try:
            candidate_results = await evaluate_fn(patched, cases)
        except BudgetExceeded:
            reason = "quota_exhausted" if getattr(usage, "quota_exhausted", False) else "budget_exhausted"
            break
        if getattr(usage, "quota_exhausted", False):
            reason = "quota_exhausted"
            break
        rate, overall, _, _ = _rates(candidate_results)
        improved = _improved(best_rate, best_overall, rate, overall)
        logs.append(
            IterationLog(
                iteration=iteration,
                failure_categories=failure_counts(best_results),
                changes=changes,
                cases_addressed=addressed,
                kept=improved,
                score_before=best_overall,
                score_after=overall,
                pass_rate_before=best_rate,
                pass_rate_after=rate,
                tokens=max(0, usage.total - before_tokens),
                elapsed_seconds=round(time.perf_counter() - tick, 3),
                config_before=snapshot(best_definition),
                config_after=snapshot(patched),
            )
        )
        if improved:
            best_definition = patched
            best_results = candidate_results
            best_rate, best_overall = rate, overall
        else:
            reason = "no_improvement"
            break
    else:
        reason = "max_iterations"
    if best_rate is not None and best_rate >= settings.target_pass_rate and reason == "max_iterations":
        reason = "target_reached"
    outcome = OptimizationOutcome(
        definition=best_definition,
        results=best_results,
        baseline_results=baseline_results,
        logs=logs,
        stopped_reason=reason,
        pass_rate=best_rate,
        overall=best_overall,
    )
    return outcome


def _improved(
    old_rate: float | None,
    old_overall: float | None,
    new_rate: float | None,
    new_overall: float | None,
) -> bool:
    if new_rate is None:
        return False
    if old_rate is None or new_rate > old_rate + 1e-9:
        return True
    if abs(new_rate - (old_rate or 0)) <= 1e-9 and (new_overall or 0) > (old_overall or 0) + 1e-6:
        return True
    return False


def _rates(results: list[EvalResult]) -> tuple[float | None, float | None, int, int]:
    from forge.evaluation import summarize

    return summarize(results)


def _change(parameter: str, before, after, reason: str, cases: list[str]) -> ChangeRecord:
    return ChangeRecord(parameter=parameter, before=before, after=after, reason=reason, cases=cases)
