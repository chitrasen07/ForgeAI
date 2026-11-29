from __future__ import annotations

from pathlib import Path

from forge.retrieval import HashEmbedder, chunk_document, get_or_build_index, parse_document
from forge.schemas import DocumentInventoryItem, Requirements
from forge.tools import catalogue_arguments, resolve_tools, run_tool, safe_calculate, select_tools
from forge.tools import ToolContext


def _requirements(
    brief: str,
    documents: list[DocumentInventoryItem] | None = None,
    capabilities: list[str] | None = None,
) -> Requirements:
    return Requirements(
        agent_objective="Help the user with the supplied files.",
        target_audience="Staff",
        scope=["Use the documents"],
        tone="direct",
        must_answer_topics=["the documented rules"],
        must_refuse_topics=["topics the documents do not cover"],
        required_capabilities=capabilities or [],
        document_inventory=documents or [],
        brief=brief,
    )


def test_calculator_is_arithmetic_only() -> None:
    assert safe_calculate("(1 + 2) * 3") == 9
    assert safe_calculate("3 * 240 = 720") == 720
    assert safe_calculate("2 ** 3") == 8
    for expression in ["__import__('os')", "import os", "sin(1)", "a + 1", "2**20"]:
        try:
            safe_calculate(expression)
        except ValueError:
            continue
        raise AssertionError(f"{expression} should have been rejected")
    try:
        safe_calculate("1 / 0")
    except ValueError as exc:
        assert "zero" in str(exc).lower()
    else:
        raise AssertionError("division by zero should fail")


def test_csv_lookup_returns_row_numbers(tmp_path: Path) -> None:
    path = tmp_path / "catalogue.csv"
    path.write_text(
        "sku,name,unit_price_usd\nIMP-100,Bronze impeller,240\nVAL-610,Sea chest valve,640\n",
        encoding="utf-8",
    )
    document = parse_document(path)
    result = run_tool("csv_lookup", {"query": "IMP-100", "limit": 3}, ToolContext(tables=document.tables))
    assert result["ok"] is True
    assert result["data"]["matches"][0]["row"] == 2
    assert "240" in result["data"]["matches"][0]["text"]


def test_unknown_tool_is_rejected_and_hr_does_not_get_weather() -> None:
    accepted, rejected = resolve_tools(["weather", "teleport"], [])
    assert accepted == []
    assert "teleport" in rejected
    hr = _requirements(
        Path("demos/hr/brief.txt").read_text(encoding="utf-8"),
        [DocumentInventoryItem(name="spare_parts_catalogue.csv", doc_type="csv", characters=10, summary="")],
        capabilities=["answer leave, attendance, and benefits questions"],
    )
    assert select_tools(hr) == []
    procurement = _requirements(
        "Answer procurement questions for vessel engineers.",
        [DocumentInventoryItem(name="notes.txt", doc_type="txt", characters=10, summary="")],
        capabilities=["search the spare parts catalogue", "calculate order costs"],
    )
    tools = select_tools(procurement)
    assert tools == ["calculator", "csv_lookup"]


def test_retrieval_finds_rare_term_and_reuses_index(tmp_path: Path) -> None:
    first = tmp_path / "alpha.txt"
    second = tmp_path / "beta.txt"
    first.write_text(
        "The xylophone policy alpha grants 9 days of practice time to each musician in the hall.\n",
        encoding="utf-8",
    )
    second.write_text(
        "The cafeteria menu lists soup and bread on every weekday for visiting musicians.\n",
        encoding="utf-8",
    )
    documents = [parse_document(first), parse_document(second)]
    for document in documents:
        document.chunks = chunk_document(document, 400, 40)
    embedder = HashEmbedder()
    index = get_or_build_index(
        documents,
        chunk_size=400,
        chunk_overlap=40,
        embedder=embedder,
        index_dir=tmp_path / "index",
        cache_dir=tmp_path / "cache",
    )
    hits = index.search("xylophone policy alpha", top_k=2, threshold=0.0, strategy="hybrid")
    assert hits
    assert hits[0]["document"] == "alpha.txt"
    assert hits[0]["chunk_id"]
    embedder.encoded = 0
    original = embedder.encode

    def counting(texts):
        embedder.encoded += 1
        return original(texts)

    embedder.encode = counting
    again = get_or_build_index(
        documents,
        chunk_size=400,
        chunk_overlap=40,
        embedder=embedder,
        index_dir=tmp_path / "index",
        cache_dir=tmp_path / "cache",
    )
    assert again.chunks[0].chunk_id == index.chunks[0].chunk_id
    assert embedder.encoded == 0
    keyword = index.search("xylophone", top_k=1, threshold=0.99, strategy="keyword")
    assert keyword and keyword[0]["document"] == "alpha.txt"
    empty = index.search("xylophone", top_k=2, threshold=0.99, strategy="semantic")
    assert empty == [] or empty[0]["semantic"] >= 0.99


def test_catalogue_count_min_and_filter_use_every_row() -> None:
    parsed = parse_document(Path("demos/procurement/docs/spare_parts_catalogue.csv"))
    tables = parsed.tables
    context = ToolContext(tables=tables)
    counted = run_tool("csv_lookup", catalogue_arguments("How many safety critical parts are listed?", tables), context)
    assert counted["ok"] is True
    assert counted["data"]["operation"] == "count"
    assert counted["data"]["value"] == 10
    lowest = run_tool("csv_lookup", catalogue_arguments("Which part has the lowest unit price?", tables), context)
    assert lowest["data"]["value"] == 18
    assert lowest["data"]["matches"][0]["values"]["name"] == "Zinc hull anode"
    excluded = run_tool("csv_lookup", catalogue_arguments("Which part is not safety critical?", tables), context)
    assert excluded["data"]["value"] == 5
    assert catalogue_arguments("What is the minimum order quantity for the Fuel filter element?", tables) is None


def test_named_documents_are_both_retrieved(tmp_path: Path) -> None:
    from forge.retrieval import get_or_build_index, load_folder
    from forge.runner import include_named_documents

    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "attendance_policy.txt").write_text(
        "Timesheets are due by 16:00 every Friday through the HR system for every employee.\n",
        encoding="utf-8",
    )
    (folder / "employee_leave_policy.txt").write_text(
        "Leave requests are submitted to the line manager in the HR system before the leave starts.\n",
        encoding="utf-8",
    )
    documents = load_folder(folder)
    index = get_or_build_index(
        documents,
        chunk_size=400,
        chunk_overlap=40,
        embedder=HashEmbedder(),
        index_dir=tmp_path / "index",
        cache_dir=tmp_path / "cache",
    )

    class Definition:
        retrieval_strategy = "hybrid"

    question = "What do attendance_policy.txt and employee_leave_policy.txt each state about system?"
    first = index.search(question, top_k=1, threshold=0.2, strategy="hybrid")
    covered = include_named_documents(question, first, index, Definition())
    assert {item["document"] for item in covered} == {"attendance_policy.txt", "employee_leave_policy.txt"}


def test_chunk_page_numbers(tmp_path: Path) -> None:
    import pymupdf

    path = tmp_path / "paged.pdf"
    document = pymupdf.open()
    first = document.new_page()
    first.insert_text((72, 72), "Page one records 4 days of induction for every new starter in the office.")
    second = document.new_page()
    second.insert_text((72, 72), "Page two records 6 days of induction for every transferring employee.")
    document.save(path)
    document.close()
    parsed = parse_document(path)
    chunks = chunk_document(parsed, 200, 20)
    pages = {chunk.page for chunk in chunks}
    assert 1 in pages and 2 in pages
    assert any("6 days" in chunk.text and chunk.page == 2 for chunk in chunks)
