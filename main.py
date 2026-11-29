from __future__ import annotations

import argparse
import asyncio
import importlib.util
import sys
from pathlib import Path

from forge.config import PROJECT_ROOT, load_settings
from forge.errors import ForgeError
from forge.llm import LLMClient, Usage
from forge.pipeline import run_factory, run_regression
from forge.runner import AgentRunner

DEMOS = ("hr", "procurement")


def main() -> None:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="ForgeAI agent factory")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="Build an agent from a brief and a document folder")
    build.add_argument("--brief", required=True)
    build.add_argument("--docs", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--unattended", action="store_true")
    build.add_argument("--approve", action="store_true")
    build.add_argument("--tournament", action="store_true")

    demo = commands.add_parser("demo", help="Run a synthetic demonstration through the factory")
    demo.add_argument("--name", choices=DEMOS)
    demo.add_argument("--all", action="store_true")
    demo.add_argument("--tournament", action="store_true")

    chat = commands.add_parser("chat", help="Talk to a generated agent")
    chat.add_argument("--agent", required=True, type=Path)

    regression = commands.add_parser("regression", help="Re-score a frozen eval set after document changes")
    regression.add_argument("--agent", required=True, type=Path)
    regression.add_argument("--docs", required=True, type=Path)

    args = parser.parse_args()
    try:
        if args.command == "build":
            asyncio.run(_build(args))
        elif args.command == "demo":
            asyncio.run(_demo(args))
        elif args.command == "chat":
            asyncio.run(_chat(args.agent))
        elif args.command == "regression":
            asyncio.run(_regression(args.agent, args.docs))
    except (ForgeError, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            print("\nStopped.")
            return
        print(f"ForgeAI stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


async def _build(args) -> None:
    settings = load_settings(require_llm=True)
    ask_fn = None if args.unattended else _ask
    approve_fn = _approve if args.approve else None
    scorecard = await run_factory(
        args.brief,
        args.docs,
        args.output,
        settings=settings,
        unattended=args.unattended,
        approve=args.approve,
        tournament=args.tournament,
        ask_fn=ask_fn,
        approve_fn=approve_fn,
        progress=_print_stage,
    )
    _print_scorecard(scorecard, args.output)


async def _demo(args) -> None:
    names = list(DEMOS) if args.all or not args.name else [args.name]
    if not names:
        raise ForgeError("Choose --name hr, --name procurement, or --all.")
    settings = load_settings(require_llm=True)
    for name in names:
        _ensure_demo_docs(name)
        brief = (PROJECT_ROOT / "demos" / name / "brief.txt").read_text(encoding="utf-8")
        output = PROJECT_ROOT / "artifacts" / name
        print(f"Running the {name} demonstration.")
        scorecard = await run_factory(
            brief,
            PROJECT_ROOT / "demos" / name / "docs",
            output,
            settings=settings,
            unattended=True,
            tournament=args.tournament,
            resume=True,
            progress=_print_stage,
        )
        _print_scorecard(scorecard, output)


async def _chat(agent_path: Path) -> None:
    settings = load_settings(require_llm=True)
    client = LLMClient(settings, Usage())
    runner = AgentRunner.load(agent_path, settings, client)
    print(f"{runner.definition.name}. Type exit to stop.")
    try:
        while True:
            question = input("You: ").strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                break
            turn = await runner.ask(question)
            print(turn.answer.answer)
            if turn.answer.refused and turn.answer.refusal_reason:
                print(f"Refusal: {turn.answer.refusal_reason}")
            for citation in turn.answer.citations:
                location = citation.page or citation.row or "-"
                print(f"Source: {citation.document} ({location}) {citation.quote[:180]}")
            for call in turn.tool_calls:
                if call.get("ok"):
                    print(f"Tool: {call['name']} -> {call['result'].get('data')}")
    finally:
        await client.aclose()


async def _regression(agent_path: Path, docs: Path) -> None:
    payload = await run_regression(agent_path, docs)
    print(payload["note"])


def _ensure_demo_docs(name: str) -> None:
    path = PROJECT_ROOT / "demos" / "synthesize.py"
    spec = importlib.util.spec_from_file_location("forge_synthesize", path)
    if spec is None or spec.loader is None:
        raise ForgeError(f"Cannot load document builder: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build_demo(PROJECT_ROOT / "demos" / name)


def _ask(questions: list[str]) -> list[str]:
    print("Clarifying questions:")
    replies = []
    for question in questions:
        replies.append(input(f"- {question}\n> ").strip())
    return replies


def _approve(requirements) -> bool:
    print(requirements.model_dump_json(indent=2))
    return input("Approve these requirements and build the agent? [y/N]: ").strip().lower() in {"y", "yes"}


def _print_stage(stage: str, detail: str) -> None:
    print(f"[{stage}] {detail}")


def _print_scorecard(scorecard, output: Path) -> None:
    def show(value):
        return "not executed" if value is None else f"{value:.1%}"

    print(scorecard.honest_note)
    print(f"Initial pass rate: {show(scorecard.initial_pass_rate)}")
    print(f"Final pass rate: {show(scorecard.final_pass_rate)}")
    print(f"Held-out pass rate: {show(scorecard.held_out_pass_rate)}")
    print(f"Report: {output / 'report.md'}")


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                return


if __name__ == "__main__":
    main()
