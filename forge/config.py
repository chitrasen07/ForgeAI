from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from forge.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# Developer-plan models retired on 2026-08-16. Listed only so startup errors can warn
# operators who still have them in an old environment file.
RETIRED_GROQ_MODELS = {
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
    "qwen/qwen3.6-27b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "groq/compound",
    "groq/compound-mini",
}


def read_prompt(name: str) -> str:
    path = PROMPTS_DIR / name
    if not path.is_file():
        raise ConfigError(f"Missing prompt file: {path}")
    return path.read_text(encoding="utf-8").strip()


@dataclass
class Settings:
    llm_provider: str
    groq_api_key: str
    generator_model: str
    judge_model: str
    ollama_base_url: str
    embedding_model: str
    max_iterations: int
    eval_cases: int
    max_concurrency: int
    target_pass_rate: float
    max_tokens_per_run: int
    cache_dir: Path
    fallback_models: list[str]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}.") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from exc


def load_settings(require_llm: bool = False) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    load_dotenv(override=False)

    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq"
    if provider not in {"groq", "ollama"}:
        raise ConfigError("LLM_PROVIDER must be 'groq' or 'ollama'.")

    generator = os.getenv("GENERATOR_MODEL", "").strip()
    judge = os.getenv("JUDGE_MODEL", "").strip()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    ollama = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    embedding = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
    if not embedding:
        embedding = "sentence-transformers/all-MiniLM-L6-v2"

    iterations = min(3, max(0, _env_int("MAX_ITERATIONS", 3)))
    eval_cases = max(20, _env_int("EVAL_CASES", 20))
    concurrency = min(8, max(1, _env_int("MAX_CONCURRENCY", 3)))
    target = _env_float("TARGET_PASS_RATE", 0.90)
    if not 0 < target <= 1:
        raise ConfigError("TARGET_PASS_RATE must be between 0 and 1.")
    budget = _env_int("MAX_TOKENS_PER_RUN", 100_000)
    if budget <= 0:
        raise ConfigError("MAX_TOKENS_PER_RUN must be positive.")

    settings = Settings(
        llm_provider=provider,
        groq_api_key=api_key,
        generator_model=generator,
        judge_model=judge,
        ollama_base_url=ollama.rstrip("/"),
        embedding_model=embedding,
        max_iterations=iterations,
        eval_cases=eval_cases,
        max_concurrency=concurrency,
        target_pass_rate=target,
        max_tokens_per_run=budget,
        cache_dir=PROJECT_ROOT / ".cache",
        fallback_models=_fallback_models(generator, judge),
    )
    if require_llm:
        validate_llm(settings)
    return settings


def _fallback_models(generator: str, judge: str) -> list[str]:
    raw = os.getenv("FALLBACK_MODELS", "")
    models: list[str] = []
    for item in raw.split(","):
        name = item.strip()
        if not name or name in models or name in {generator, judge} or name in RETIRED_GROQ_MODELS:
            continue
        models.append(name)
    for name in (judge, generator):
        if name and name not in models and name not in RETIRED_GROQ_MODELS:
            models.append(name)
    return models


def validate_llm(settings: Settings) -> None:
    if not settings.generator_model or not settings.judge_model:
        raise ConfigError(
            "GENERATOR_MODEL and JUDGE_MODEL must be set. Copy .env.example to .env. "
            "Current Groq production examples: openai/gpt-oss-20b (generator) and "
            "openai/gpt-oss-120b (judge). Do not use retired developer-plan IDs such as "
            "llama-3.1-8b-instant or llama-3.3-70b-versatile."
        )
    retired = {settings.generator_model, settings.judge_model} & RETIRED_GROQ_MODELS
    if settings.llm_provider == "groq" and retired:
        names = ", ".join(sorted(retired))
        raise ConfigError(
            f"Model id(s) {names} are retired on the Groq developer plan. "
            "Set GENERATOR_MODEL and JUDGE_MODEL to models your account can call, "
            "for example openai/gpt-oss-20b and openai/gpt-oss-120b."
        )
    if settings.llm_provider == "groq" and not settings.groq_api_key:
        raise ConfigError(
            "GROQ_API_KEY is missing. Add it to .env (see .env.example). "
            "Live factory runs and chat cannot start without a model provider. "
            "Offline unit tests use explicit mocks and are not demonstration results."
        )
    if settings.llm_provider == "ollama" and not settings.ollama_base_url:
        raise ConfigError("OLLAMA_BASE_URL is required when LLM_PROVIDER=ollama.")
