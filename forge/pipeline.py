from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path

from forge.config import Settings, load_settings
from forge.errors import BudgetExceeded, ForgeError, QuotaExhausted
from forge.evaluation import evaluate_cases, extract_eval_cases, generate_eval_set
from forge.generator import generate_agent, prompt_variants
from forge.intake import apply_groundability, assess_groundability, interview
from forge.llm import LLMClient, Usage
from forge.optimizer import optimization_loop
from forge.reporting import build_scorecard, make_run, regression_note, write_scorecard
from forge.retrieval import HashEmbedder, corpus_signature, get_or_build_index, load_folder
from forge.runner import AgentRunner
from forge.schemas import AgentDefinition, EvalResult, EvalSet, Requirements, Scorecard
from forge.textutil import file_sha256, sha256_text

Progress = Callable[[str, str], None]


async def run_factory(
    brief: str,
    docs_dir: Path,
    output_dir: Path,
    *,
    settings: Settings | None = None,
    client: LLMClient | None = None,
    unattended: bool = True,
    approve: bool = False,
    tournament: bool = False,
    resume: bool = False,
    stop_after: str | None = None,
    ask_fn=None,
    approve_fn=None,
    embedder=None,
    progress: Progress | None = None,
) -> Scorecard:
    settings = settings or load_settings(require_llm=client is None)
    owns_client = client is None
    if client is None:
        client = LLMClient(settings, Usage())
    started = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status: dict = {"stages": [], "output": str(output_dir)}
    mocked = getattr(client, "provider_name", settings.llm_provider) == "fake"
    saved_card = output_dir / "scorecard.json"
    if resume and saved_card.is_file():
        existing = Scorecard.model_validate_json(saved_card.read_text(encoding="utf-8"))
        if existing.final_pass_rate is not None and not str(existing.stopped_reason).startswith("failed"):
            if progress:
                progress("report", "Reused the saved scorecard. Completed cases were not executed again.")
            return existing

    def mark(stage: str, detail: str) -> None:
        status["stages"].append({"stage": stage, "detail": detail, "elapsed_seconds": round(time.perf_counter() - started, 3)})
        (output_dir / "pipeline_status.json").write_text(_json(status), encoding="utf-8")
        if progress:
            progress(stage, detail)

    try:
        published = _publish_documents(Path(docs_dir), output_dir / "documents")
        documents = load_folder(published)
        mark("documents", f"Loaded {len(documents)} documents.")
        requirements = _load_requirements(output_dir) if resume and (output_dir / "requirements.json").is_file() else None
        if requirements is None:
            requirements = await interview(
                brief,
                documents,
                client,
                unattended=unattended or approve is False and ask_fn is None,
                ask_fn=ask_fn,
            )
            grounding_embedder = embedder
            if grounding_embedder is None and not mocked:
                grounding_embedder = _production_embedder(settings)
            grounded = assess_groundability(requirements, documents, grounding_embedder)
            requirements = apply_groundability(requirements, grounded)
            _write_model(output_dir / "requirements.json", requirements)
            mark("requirements", "Requirements and groundability were saved.")
        else:
            mark("requirements", "Loaded previously saved requirements.")
        if approve and not _approved(requirements, approve_fn):
            mark("stopped", "Requirements were not approved.")
            scorecard = _incomplete_scorecard(
                requirements,
                client,
                settings,
                time.perf_counter() - started,
                "requirements_rejected",
                mocked,
            )
            write_scorecard(output_dir, scorecard)
            return scorecard
        if stop_after == "requirements":
            mark("stopped", "Stopped after requirements.")
            scorecard = _incomplete_scorecard(
                requirements,
                client,
                settings,
                time.perf_counter() - started,
                "stopped_after_requirements",
                mocked,
            )
            write_scorecard(output_dir, scorecard)
            return scorecard

        signature = corpus_signature(documents)
        saved_agent = output_dir / "agent_definition.json"
        if resume and saved_agent.is_file():
            definition = AgentDefinition.model_validate_json(saved_agent.read_text(encoding="utf-8"))
            mark("agent", f"Loaded {definition.name} with tools {definition.tools or ['none']}.")
        else:
            definition = await generate_agent(
                requirements,
                client,
                model_name=settings.generator_model,
                judge_model=settings.judge_model,
                embedding_model=getattr(embedder, "name", settings.embedding_model),
                source_hash=signature,
            )
            mark("agent", f"Drafted {definition.name} with tools {definition.tools or ['none']}.")
        active_embedder = embedder or _production_embedder(settings)
        if isinstance(active_embedder, HashEmbedder) and not mocked:
            raise ForgeError("Refusing to build a demonstration agent with the offline hash embedder.")

        eval_path = output_dir / "eval_set.json"
        if resume and eval_path.is_file():
            eval_set = EvalSet.model_validate_json(eval_path.read_text(encoding="utf-8"))
            mark("evaluation_set", "Reused the frozen evaluation set.")
        else:
            context = requirements.brief + "\n" + requirements.agent_objective
            if mocked:
                eval_set = extract_eval_cases(documents, target=settings.eval_cases, context_text=context)
            else:
                eval_set = await generate_eval_set(
                    documents,
                    client,
                    target=settings.eval_cases,
                    context_text=context,
                )
            _write_model(eval_path, eval_set)
        frozen_digest = file_sha256(eval_path) if eval_path.is_file() else sha256_text(eval_set.model_dump_json())
        if not eval_path.is_file():
            _write_model(eval_path, eval_set)
            frozen_digest = file_sha256(eval_path)
        mark("evaluation_set", f"Frozen {len(eval_set.cases)} evaluation cases.")

        if tournament and not mocked:
            definition = await _tournament(definition, eval_set, documents, active_embedder, client, settings, output_dir)
            mark("tournament", "Selected the prompt variant with the higher sample score.")

        index = _index_for(definition, documents, active_embedder, output_dir, settings)
        _write_model(output_dir / "agent_definition.json", definition)
        mark("index", f"Index contains {len(index.chunks)} chunks.")

        optimize_cases = [case for case in eval_set.cases if case.split == "optimize"]
        held_cases = [case for case in eval_set.cases if case.split == "held_out"]

        checkpoint = _load_checkpoint(output_dir / "case_checkpoint.json")

        async def evaluate(defn: AgentDefinition, cases):
            nonlocal index
            if defn.chunk_size != index.chunk_size or defn.chunk_overlap != index.chunk_overlap:
                index = _index_for(defn, documents, active_embedder, output_dir, settings)
            runner = AgentRunner(definition=defn, index=index, client=client, settings=settings)
            pending: list = []
            reused: dict[str, EvalResult] = {}
            for case in cases:
                saved = checkpoint.get(_case_key(defn, case.case_id))
                if saved and saved.get("error") is None and saved.get("scores"):
                    reused[case.case_id] = EvalResult.model_validate(saved)
                else:
                    pending.append(case)
            fresh = await evaluate_cases(runner, pending, None if mocked else client, settings.judge_model) if pending else []
            for result in fresh:
                if result.error is None and result.scores is not None:
                    checkpoint[_case_key(defn, result.case_id)] = result.model_dump(mode="json")
            if fresh:
                _write_json(output_dir / "case_checkpoint.json", checkpoint)
            by_id = {result.case_id: result for result in fresh}
            by_id.update(reused)
            return [by_id[case.case_id] for case in cases if case.case_id in by_id]

        outcome = await optimization_loop(definition, optimize_cases, evaluate, settings, client.usage)
        if file_sha256(eval_path) != frozen_digest:
            raise ForgeError("Evaluation expectations changed during optimization. The run was aborted.")
        best = outcome.definition
        index = _index_for(best, documents, active_embedder, output_dir, settings)
        _write_model(output_dir / "agent_definition.json", best)
        baseline_run = make_run("baseline", outcome.baseline_results)
        _write_model(output_dir / "baseline_evaluation.json", baseline_run)
        final_run = make_run("final", outcome.results)
        _write_model(output_dir / "final_evaluation.json", final_run)
        _write_json(output_dir / "optimization_log.json", [log.model_dump(mode="json") for log in outcome.logs])
        mark("optimize", f"Stopped: {outcome.stopped_reason}.")

        held_run = None
        if held_cases and client.usage.total < settings.max_tokens_per_run:
            try:
                held_results = await evaluate(best, held_cases)
                held_run = make_run("held_out", held_results)
                _write_model(output_dir / "heldout_evaluation.json", held_run)
                mark("held_out", f"Held-out pass rate {held_run.pass_rate}.")
            except BudgetExceeded as exc:
                mark("held_out", f"Held-out evaluation was not run: {exc}")
        elif held_cases:
            mark("held_out", "Held-out evaluation was skipped because the token budget was exhausted.")

        if file_sha256(eval_path) != frozen_digest:
            raise ForgeError("Evaluation expectations changed during held-out evaluation.")
        scorecard = build_scorecard(
            agent_name=best.name,
            provider=getattr(client, "provider_name", settings.llm_provider),
            generator_model=settings.generator_model,
            judge_model=settings.judge_model,
            requirements=requirements,
            tools=best.tools,
            baseline=baseline_run,
            final=final_run,
            held_out=held_run,
            logs=outcome.logs,
            tokens=client.usage.to_dict(),
            latency_seconds=time.perf_counter() - started,
            stopped_reason=outcome.stopped_reason,
            target_pass_rate=settings.target_pass_rate,
            mocked=mocked,
            eval_notes=eval_set.notes,
        )
        write_scorecard(output_dir, scorecard)
        _write_json(output_dir / "usage.json", client.usage.usage_record())
        mark("report", "Scorecard and report were written from executed cases.")
        return scorecard
    except QuotaExhausted as exc:
        mark("stopped", str(exc))
        if not (output_dir / "scorecard.json").is_file():
            scorecard = _incomplete_scorecard(
                _load_requirements(output_dir),
                client,
                settings,
                time.perf_counter() - started,
                f"quota_exhausted: {exc}",
                mocked,
            )
            write_scorecard(output_dir, scorecard)
            _write_json(output_dir / "usage.json", client.usage.usage_record())
            return scorecard
        raise
    except Exception as exc:
        mark("failed", str(exc))
        if not (output_dir / "scorecard.json").is_file():
            scorecard = _incomplete_scorecard(
                _load_requirements(output_dir),
                client,
                settings,
                time.perf_counter() - started,
                f"failed: {exc}",
                mocked,
            )
            write_scorecard(output_dir, scorecard)
        raise
    finally:
        if owns_client:
            await client.aclose()


async def run_regression(
    agent_path: Path,
    docs_dir: Path,
    *,
    settings: Settings | None = None,
    client: LLMClient | None = None,
) -> dict:
    settings = settings or load_settings(require_llm=True)
    owns_client = client is None
    client = client or LLMClient(settings, Usage())
    try:
        path = Path(agent_path)
        definition = AgentDefinition.model_validate_json(path.read_text(encoding="utf-8"))
        root = path.parent
        eval_path = root / "eval_set.json"
        if not eval_path.is_file():
            raise ForgeError(f"Frozen eval set not found next to the agent: {eval_path}")
        before = eval_path.read_text(encoding="utf-8")
        eval_set = EvalSet.model_validate_json(before)
        documents = load_folder(docs_dir)
        signature = corpus_signature(documents)
        changed = signature != definition.source_hash
        embedder = _production_embedder(settings)
        index = get_or_build_index(
            documents,
            chunk_size=definition.chunk_size,
            chunk_overlap=definition.chunk_overlap,
            embedder=embedder,
            index_dir=root / "regression_index",
            cache_dir=settings.cache_dir,
        )
        runner = AgentRunner(definition=definition, index=index, client=client, settings=settings)
        results = await evaluate_cases(runner, eval_set.cases, client, settings.judge_model)
        if eval_path.read_text(encoding="utf-8") != before:
            raise ForgeError("Regression changed the frozen evaluation expectations.")
        run = make_run("regression", results)
        previous = None
        scorecard_path = root / "scorecard.json"
        if scorecard_path.is_file():
            previous = Scorecard.model_validate_json(scorecard_path.read_text(encoding="utf-8")).final_pass_rate
        note = regression_note(previous, run.pass_rate, changed)
        payload = {"documents_changed": changed, "previous_pass_rate": previous, "regression": run.model_dump(mode="json"), "note": note}
        (root / "regression_report.json").write_text(_json(payload), encoding="utf-8")
        (root / "regression_report.md").write_text(f"# Regression\n\n{note}\n", encoding="utf-8")
        return payload
    finally:
        if owns_client:
            await client.aclose()


def _publish_documents(source: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        return destination
    for existing in destination.iterdir():
        if existing.is_file():
            existing.unlink()
    for item in source.iterdir():
        if item.is_file() and item.suffix.lower() in {".pdf", ".csv", ".txt", ".md", ".markdown"}:
            shutil.copy2(item, destination / item.name)
    return destination


def _index_for(definition, documents, embedder, output_dir: Path, settings: Settings):
    return get_or_build_index(
        documents,
        chunk_size=definition.chunk_size,
        chunk_overlap=definition.chunk_overlap,
        embedder=embedder,
        index_dir=output_dir / definition.index_dir,
        cache_dir=settings.cache_dir,
    )


def _production_embedder(settings: Settings):
    from forge.retrieval import SentenceTransformerEmbedder

    if settings.embedding_model == "hash-v1":
        raise ForgeError("hash-v1 embeddings are for offline tests only and cannot be used for demonstrations.")
    return SentenceTransformerEmbedder(settings.embedding_model)


async def _tournament(definition, eval_set: EvalSet, documents, embedder, client, settings, output_dir: Path):
    sample = [case for case in eval_set.cases if case.split == "optimize"][:4]
    if len(sample) < 2:
        return definition
    best = definition
    best_rate = -1.0
    index = _index_for(definition, documents, embedder, output_dir, settings)
    for candidate in prompt_variants(definition):
        if candidate.chunk_size != index.chunk_size:
            index = _index_for(candidate, documents, embedder, output_dir, settings)
        runner = AgentRunner(definition=candidate, index=index, client=client, settings=settings)
        results = await evaluate_cases(runner, sample, None, settings.judge_model)
        run = make_run("tournament", results)
        rate = -1.0 if run.pass_rate is None else run.pass_rate
        if rate > best_rate:
            best = candidate
            best_rate = rate
    return best


def _approved(requirements: Requirements, approve_fn) -> bool:
    if approve_fn is None:
        return False
    return bool(approve_fn(requirements))


def _load_requirements(output_dir: Path) -> Requirements | None:
    path = output_dir / "requirements.json"
    if not path.is_file():
        return None
    return Requirements.model_validate_json(path.read_text(encoding="utf-8"))


def _incomplete_scorecard(requirements, client, settings, latency, reason, mocked) -> Scorecard:
    return build_scorecard(
        agent_name=requirements.agent_objective if requirements else "ForgeAI agent",
        provider=getattr(client, "provider_name", settings.llm_provider),
        generator_model=settings.generator_model,
        judge_model=settings.judge_model,
        requirements=requirements,
        tools=[],
        baseline=None,
        final=None,
        held_out=None,
        logs=[],
        tokens=client.usage.to_dict(),
        latency_seconds=latency,
        stopped_reason=reason,
        target_pass_rate=settings.target_pass_rate,
        mocked=mocked,
    )


def _case_key(definition: AgentDefinition, case_id: str) -> str:
    raw = "|".join(
        [
            definition.system_prompt,
            definition.retrieval_strategy,
            str(definition.top_k),
            str(definition.similarity_threshold),
            case_id,
        ]
    )
    return f"{sha256_text(raw)[:16]}:{case_id}"


def _load_checkpoint(path: Path) -> dict:
    import json

    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_model(path: Path, model) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2), encoding="utf-8")


def _write_json(path: Path, payload) -> None:
    import json

    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _json(payload) -> str:
    import json

    return json.dumps(payload, indent=2)
