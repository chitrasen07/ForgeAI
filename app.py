from __future__ import annotations

import asyncio
import json
from pathlib import Path

import streamlit as st

from forge.config import PROJECT_ROOT, load_settings
from forge.errors import ForgeError
from forge.llm import LLMClient, Usage
from forge.pipeline import run_factory
from forge.runner import AgentRunner

st.set_page_config(page_title="ForgeAI", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; max-width: 1180px;}
    div[data-testid="stMetric"] {background: #1A212B; border: 1px solid #2A3340; padding: 0.6rem 0.8rem; border-radius: 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "Agent Factory",
    "Requirements",
    "Build Pipeline",
    "Evaluation Dashboard",
    "Optimization History",
    "Generated Agent Playground",
    "Artifacts",
]


def _folder() -> Path:
    default = str(PROJECT_ROOT / "artifacts" / "hr")
    chosen = st.session_state.get("artifact_dir", default)
    return Path(chosen)


def _read_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _rate(value) -> str:
    if value is None:
        return "not executed"
    return f"{float(value):.1%}"


def main() -> None:
    st.sidebar.title("ForgeAI")
    st.sidebar.caption("Build a grounded agent from a brief and documents.")
    page = st.sidebar.radio("Section", PAGES)
    artifact = st.sidebar.text_input("Artifact folder", str(_folder()))
    st.session_state["artifact_dir"] = artifact
    folder = Path(artifact)
    if page == "Agent Factory":
        _factory(folder)
    elif page == "Requirements":
        _requirements(folder)
    elif page == "Build Pipeline":
        _pipeline(folder)
    elif page == "Evaluation Dashboard":
        _evaluation(folder)
    elif page == "Optimization History":
        _optimization(folder)
    elif page == "Generated Agent Playground":
        _playground(folder)
    else:
        _artifacts(folder)


def _factory(folder: Path) -> None:
    st.header("Agent Factory")
    brief = st.text_area("Agent brief", height=140, placeholder="Describe the agent in one paragraph.")
    uploads = st.file_uploader(
        "Knowledge documents",
        type=["pdf", "csv", "txt", "md"],
        accept_multiple_files=True,
    )
    unattended = st.checkbox("Unattended mode (record assumptions instead of asking questions)", value=True)
    output = st.text_input("Output folder", str(folder))
    col1, col2 = st.columns(2)
    draft = col1.button("1. Draft requirements", type="secondary")
    build = col2.button("2. Build from saved requirements", type="primary", disabled=not (Path(output) / "requirements.json").is_file())
    full = st.button("Build in one step", type="primary")
    if not (draft or build or full):
        st.info("Upload documents and run the factory. Scores appear only after a real run.")
        return
    if not brief.strip() or not uploads:
        st.error("A brief and at least one document are required.")
        return
    docs = Path(output) / "uploads"
    docs.mkdir(parents=True, exist_ok=True)
    for item in docs.iterdir():
        if item.is_file():
            item.unlink()
    for upload in uploads:
        (docs / upload.name).write_bytes(upload.getvalue())
    try:
        settings = load_settings(require_llm=True)
    except ForgeError as exc:
        st.error(str(exc))
        return
    status = st.status("Running the factory", expanded=True)

    def progress(stage: str, detail: str) -> None:
        status.write(f"{stage}: {detail}")

    try:
        scorecard = asyncio.run(
            run_factory(
                brief,
                docs,
                Path(output),
                settings=settings,
                unattended=unattended,
                resume=build,
                stop_after="requirements" if draft else None,
                progress=progress,
            )
        )
    except ForgeError as exc:
        status.update(label="Factory stopped", state="error")
        st.error(str(exc))
        return
    status.update(label="Factory finished", state="complete")
    st.write(scorecard.honest_note)
    columns = st.columns(3)
    columns[0].metric("Initial pass rate", _rate(scorecard.initial_pass_rate))
    columns[1].metric("Final pass rate", _rate(scorecard.final_pass_rate))
    columns[2].metric("Held-out pass rate", _rate(scorecard.held_out_pass_rate))


def _requirements(folder: Path) -> None:
    st.header("Requirements")
    payload = _read_json(folder / "requirements.json")
    if not payload:
        st.info("No requirements.json in this folder yet.")
        return
    st.subheader(payload.get("agent_objective", "Objective"))
    st.write(f"Audience: {payload.get('target_audience', '')}")
    st.write(f"Tone: {payload.get('tone', '')}")
    left, right = st.columns(2)
    left.write("Must answer")
    left.write(payload.get("must_answer_topics") or [])
    right.write("Must refuse")
    right.write(payload.get("must_refuse_topics") or [])
    st.subheader("Knowledge gaps")
    rows = payload.get("groundability") or []
    if rows:
        st.dataframe(rows, use_container_width=True)
    else:
        st.write("No groundability records.")
    st.subheader("Assumptions")
    for item in payload.get("assumptions") or []:
        st.write(f"- {item}")
    st.subheader("Document inventory")
    st.dataframe(payload.get("document_inventory") or [], use_container_width=True)


def _pipeline(folder: Path) -> None:
    st.header("Build pipeline")
    payload = _read_json(folder / "pipeline_status.json")
    if not payload:
        st.info("No pipeline status in this folder yet.")
        return
    st.dataframe(payload.get("stages") or [], use_container_width=True)


def _evaluation(folder: Path) -> None:
    st.header("Evaluation")
    scorecard = _read_json(folder / "scorecard.json")
    if not scorecard:
        st.info("No scorecard in this folder yet. Run the factory to produce scores.")
        return
    if scorecard.get("mocked"):
        st.warning(scorecard.get("honest_note"))
    else:
        st.write(scorecard.get("honest_note"))
    columns = st.columns(3)
    columns[0].metric("Initial", _rate(scorecard.get("initial_pass_rate")))
    columns[1].metric("Final", _rate(scorecard.get("final_pass_rate")))
    columns[2].metric("Held out", _rate(scorecard.get("held_out_pass_rate")))
    categories = [
        {"category": name, **stats}
        for name, stats in (scorecard.get("category_performance") or {}).items()
    ]
    if categories:
        st.bar_chart(
            {row["category"]: row["passed"] / row["executed"] if row["executed"] else 0 for row in categories}
        )
        st.dataframe(categories, use_container_width=True)
    st.subheader("Failed cases")
    st.dataframe(scorecard.get("failed_cases") or [], use_container_width=True)
    st.subheader("Execution errors")
    errors = scorecard.get("execution_errors") or []
    st.write("None." if not errors else errors)


def _optimization(folder: Path) -> None:
    st.header("Optimization history")
    logs = _read_json(folder / "optimization_log.json")
    if logs is None:
        st.info("No optimization log in this folder yet.")
        return
    if not logs:
        st.write("The log is empty. Optimization did not record an iteration.")
        return
    rows = []
    for item in logs:
        rows.append(
            {
                "iteration": item.get("iteration"),
                "pass_rate_before": item.get("pass_rate_before"),
                "pass_rate_after": item.get("pass_rate_after"),
                "kept": item.get("kept"),
                "tokens": item.get("tokens"),
                "seconds": item.get("elapsed_seconds"),
                "changes": "; ".join(change.get("parameter", "") for change in item.get("changes") or []),
                "reason": "; ".join(change.get("reason", "") for change in item.get("changes") or []),
            }
        )
    st.dataframe(rows, use_container_width=True)


def _playground(folder: Path) -> None:
    st.header("Generated agent")
    definition = folder / "agent_definition.json"
    if not definition.is_file():
        st.info("No agent_definition.json in this folder yet.")
        return
    st.write(f"Loaded `{definition.name}` from `{folder}`.")
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    question = st.chat_input("Ask the agent")
    if not question:
        return
    st.session_state["messages"].append({"role": "user", "content": question})
    try:
        settings = load_settings(require_llm=True)
    except ForgeError as exc:
        st.error(str(exc))
        return
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state["messages"][:-1]
    ]
    try:
        answer, citations = asyncio.run(_ask(definition, settings, question, history))
    except ForgeError as exc:
        st.error(str(exc))
        return
    st.session_state["messages"].append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)
        for citation in citations:
            st.caption(f"{citation.document}: {citation.quote[:240]}")


async def _ask(definition: Path, settings, question: str, history: list[dict]):
    client = LLMClient(settings, Usage())
    try:
        runner = AgentRunner.load(definition, settings, client)
        turn = await runner.ask(question, history=history)
        return turn.answer.answer, turn.answer.citations
    finally:
        await client.aclose()


def _artifacts(folder: Path) -> None:
    st.header("Artifacts")
    if not folder.is_dir():
        st.info("The artifact folder does not exist yet.")
        return
    files = [path for path in sorted(folder.rglob("*")) if path.is_file() and path.suffix in {".json", ".md", ".csv", ".txt"}]
    if not files:
        st.info("No downloadable artifacts yet.")
        return
    for path in files:
        st.download_button(
            label=str(path.relative_to(folder)),
            data=path.read_bytes(),
            file_name=path.name,
            key=str(path),
        )


main()
