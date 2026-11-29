from __future__ import annotations

import asyncio
from pathlib import Path

import pymupdf
import pytest

from forge.config import Settings, load_settings
from forge.errors import BudgetExceeded, ConfigError, QuotaExhausted
from forge.evaluation import leaks_answer, order_swapped_scores
from forge.llm import LLMClient, Usage, _daily_limit, _retry_delay, model_chain
from forge.retrieval import parse_document
from forge.textutil import contains


def test_pdf_txt_md_and_csv_parsing(tmp_path: Path) -> None:
    pdf_path = tmp_path / "policy.pdf"
    document = pymupdf.open()
    page = document.new_page()
    long_sentence = (
        "Employees on the night rotation receive 14 days of recovery leave after each completed voyage."
    )
    page.insert_text((72, 72), long_sentence)
    page2 = document.new_page()
    page2.insert_text((72, 72), "The second page states that overtime is recorded after 18:00 local time.")
    document.save(pdf_path)
    document.close()
    parsed = parse_document(pdf_path)
    assert parsed.doc_type == "pdf"
    assert parsed.page_count == 2
    assert contains(parsed.text, "14 days of recovery leave")

    text_path = tmp_path / "notes.txt"
    text_path.write_text("Desk copies stay in the reading room and are not loaned overnight.\n", encoding="utf-8")
    assert "reading room" in parse_document(text_path).text

    markdown = tmp_path / "guide.md"
    markdown.write_text("# Guide\n\nMembers may renew one standard loan when no hold exists.\n", encoding="utf-8")
    assert parse_document(markdown).doc_type == "markdown"

    table = tmp_path / "parts.csv"
    table.write_text(
        "sku,name,category,unit_price_usd,supplier_id,lead_time_days,min_order_qty,stock_port,safety_critical\n"
        "IMP-100,Bronze impeller,Pumps,240,SUP-01,12,1,Rotterdam,yes\n",
        encoding="utf-8",
    )
    csv_doc = parse_document(table)
    assert csv_doc.row_count == 1
    assert "unit price 240 USD" in csv_doc.text
    assert csv_doc.tables[0]["rows"][0]["line"] == 2


def test_wrapped_pdf_sentence_is_rejoined(tmp_path: Path) -> None:
    path = tmp_path / "wrap.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Employees receive 18 days of annual")
    page.insert_text((72, 90), "leave each leave year.")
    document.save(path)
    document.close()
    parsed = parse_document(path)
    assert contains(parsed.text, "Employees receive 18 days of annual leave each leave year.")


def test_config_clamps_iterations_and_requires_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_ITERATIONS", "9")
    monkeypatch.setenv("EVAL_CASES", "10")
    monkeypatch.setenv("GENERATOR_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("JUDGE_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    settings = load_settings(require_llm=False)
    assert settings.max_iterations == 3
    assert settings.eval_cases == 20
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        load_settings(require_llm=True)


def test_retired_model_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GENERATOR_MODEL", "llama-3.1-8b-instant")
    monkeypatch.setenv("JUDGE_MODEL", "openai/gpt-oss-120b")
    with pytest.raises(ConfigError, match="retired"):
        load_settings(require_llm=True)


def test_budget_blocks_before_a_provider_call(tmp_path: Path) -> None:
    settings = load_settings(require_llm=False)
    settings.max_tokens_per_run = 5
    settings.cache_dir = tmp_path
    client = LLMClient(settings, Usage())
    client.usage.prompt_tokens = 5

    async def call():
        await client.complete([{"role": "user", "content": "hello"}], model="test-model")

    with pytest.raises(BudgetExceeded):
        asyncio.run(call())


def test_order_swap_cancels_position_bias() -> None:
    async def biased(left: str, right: str) -> dict[str, float]:
        return {"first": 1.0, "second": 0.0}

    left, right = asyncio.run(order_swapped_scores(biased, "alpha", "beta"))
    assert left == pytest.approx(0.5)
    assert right == pytest.approx(0.5)


def test_answer_leak_detects_fact_numbers() -> None:
    assert leaks_answer("How many days of annual leave?", "18 days of annual leave") is False
    assert leaks_answer("Is the allowance 18 days?", "18 days of annual leave") is True


def test_daily_token_limit_is_separate_from_a_short_retry() -> None:
    daily = Exception("Rate limit reached for tokens per day (TPD). Please try again in 180s")
    minute = Exception("Rate limit reached for tokens per minute (TPM). Please try again in 45s")
    assert _daily_limit(daily) is True
    assert _daily_limit(minute) is False
    assert _retry_delay(minute, 1.0) <= 10
    assert _retry_delay(daily, 1.0) <= 10
    assert 0.2 <= _retry_delay(Exception("Please try again in 240ms"), 1.0) <= 1


def test_model_chain_skips_exhausted_and_unavailable_models() -> None:
    assert model_chain("a", ["b", "a", "c", "b"], {"c"}, {"a", "b", "c"}) == ["a", "b"]
    assert model_chain("a", ["b"], set(), {"b"}) == ["b"]
    assert model_chain("a", ["a"], {"a"}, None) == []


def test_daily_quota_falls_back_once_without_sleeping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        llm_provider="groq",
        groq_api_key="",
        generator_model="primary",
        judge_model="judge",
        ollama_base_url="http://localhost:11434",
        embedding_model="hash-v1",
        max_iterations=3,
        eval_cases=20,
        max_concurrency=1,
        target_pass_rate=0.9,
        max_tokens_per_run=1000,
        cache_dir=tmp_path,
        fallback_models=["fallback-model"],
    )
    client = LLMClient(settings)
    sleeps: list[float] = []

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    calls: list[str] = []

    async def fake_groq(self, messages, model, temperature, max_tokens):
        calls.append(model)
        if model == "primary":
            raise RuntimeError("tokens per day (TPD). Please try again in 400s")
        return '{"ok": true}', 1, 1

    async def no_models(self) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    monkeypatch.setattr(LLMClient, "_groq_complete", fake_groq)
    monkeypatch.setattr(LLMClient, "_load_models", no_models)
    text = asyncio.run(client.complete([{"role": "user", "content": "hi"}], model="primary"))
    assert text == '{"ok": true}'
    assert calls == ["primary", "fallback-model"]
    assert sleeps == []
    assert client.usage.fallbacks == [{"from": "primary", "to": "fallback-model", "reason": "daily_quota"}]

    async def exhausted(self, messages, model, temperature, max_tokens):
        raise RuntimeError("tokens per day (TPD)")

    monkeypatch.setattr(LLMClient, "_groq_complete", exhausted)
    with pytest.raises(QuotaExhausted):
        asyncio.run(client.complete([{"role": "user", "content": "again"}], model="primary"))
    assert client.usage.quota_exhausted is True
    assert sleeps == []
