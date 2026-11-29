from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from forge.config import Settings
from forge.errors import BudgetExceeded, ForgeError, QuotaExhausted

logger = logging.getLogger(__name__)


class Usage:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.cached_calls = 0
        self.quota_exhausted = False
        self.fallbacks: list[dict[str, str]] = []
        self._lock = asyncio.Lock()

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    async def add(self, prompt_tokens: int, completion_tokens: int, *, cached: bool = False) -> None:
        async with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.calls += 1
            if cached:
                self.cached_calls += 1

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total,
            "calls": self.calls,
            "cached_calls": self.cached_calls,
            "fallback_count": len(self.fallbacks),
        }

    def usage_record(self) -> dict[str, int | list]:
        record: dict[str, int | list] = dict(self.to_dict())
        record["fallbacks"] = list(self.fallbacks)
        return record


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ForgeError("Model response did not contain a JSON object.")
    return json.loads(cleaned[start : end + 1])


def _coerce(data: dict[str, Any], model: type[BaseModel]) -> dict[str, Any]:
    coerced = dict(data)
    for name, field in model.model_fields.items():
        if name not in coerced or coerced[name] is None:
            continue
        annotation = field.annotation
        origin = getattr(annotation, "__origin__", None)
        if origin is list and isinstance(coerced[name], str):
            text = coerced[name].strip()
            coerced[name] = [line.strip() for line in text.splitlines() if line.strip()] or [text]
        if origin is list and isinstance(coerced[name], dict):
            coerced[name] = [coerced[name]]
        if name == "citations" and isinstance(coerced[name], list):
            coerced[name] = [_citation(item) for item in coerced[name]]
    return coerced


def _citation(item: Any) -> Any:
    if not isinstance(item, dict) or item.get("document"):
        return item
    copied = dict(item)
    copied["document"] = copied.get("source") or copied.get("document_name") or copied.get("file") or ""
    return copied


class LLMClient:
    """Shared Groq or Ollama client with retries, a response cache, and a token budget."""

    provider_name = "unconfigured"

    def __init__(self, settings: Settings, usage: Usage | None = None) -> None:
        self.settings = settings
        self.usage = usage or Usage()
        self.provider_name = settings.llm_provider
        self._cache: dict[str, str] = {}
        self._groq: Any = None
        self._http: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()
        self._not_before = 0.0
        self._exhausted_models: set[str] = set()
        self._available_models: set[str] | None = None
        self._models_checked = False
        cache_path = settings.cache_dir / "llm_responses.json"
        self._cache_path = cache_path
        if cache_path.is_file():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._cache = {}

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    def _cache_key(self, model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        payload = json.dumps(
            {"m": model, "t": temperature, "max_tokens": max_tokens, "messages": messages},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _save_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")

    def _reserve(self) -> None:
        if self.usage.total >= self.settings.max_tokens_per_run:
            raise BudgetExceeded(
                f"Token budget of {self.settings.max_tokens_per_run} is exhausted "
                f"({self.usage.total} tokens already counted). "
                "Remaining work was not executed and is not scored as a pass."
            )

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> str:
        model_name = model or self.settings.generator_model
        key = self._cache_key(model_name, messages, temperature, max_tokens)
        cached = self._cache.get(key)
        if cached is not None:
            await self.usage.add(0, 0, cached=True)
            return cached
        self._reserve()
        text, prompt_tokens, completion_tokens = await self._complete_with_retries(
            messages, model_name, temperature, max_tokens
        )
        await self.usage.add(prompt_tokens, completion_tokens)
        async with self._lock:
            self._cache[key] = text
            self._save_cache()
        return text

    async def complete_model(
        self,
        messages: list[dict[str, str]],
        schema: type[BaseModel],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> BaseModel:
        fields = ", ".join(schema.model_fields)
        instructed = list(messages)
        instructed[-1] = {
            "role": instructed[-1]["role"],
            "content": (
                instructed[-1]["content"]
                + f"\n\nReturn one JSON object with these fields: {fields}. "
                + "Do not wrap it in markdown."
            ),
        }
        raw = await self.complete(instructed, model=model, temperature=temperature, max_tokens=max_tokens)
        try:
            return schema.model_validate(_coerce(parse_json_object(raw), schema))
        except (ForgeError, ValidationError, json.JSONDecodeError) as exc:
            repair = instructed + [
                {"role": "assistant", "content": raw[:4000]},
                {
                    "role": "user",
                    "content": (
                        "The previous response failed validation: "
                        f"{exc}. Return only a corrected JSON object."
                    ),
                },
            ]
            retried = await self.complete(repair, model=model, temperature=0, max_tokens=max_tokens)
            try:
                return schema.model_validate(_coerce(parse_json_object(retried), schema))
            except (ForgeError, ValidationError, json.JSONDecodeError) as second:
                raise ForgeError(f"Structured output for {schema.__name__} was invalid: {second}") from second

    async def _complete_with_retries(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        if self.usage.quota_exhausted:
            raise QuotaExhausted(
                "Daily token quota is exhausted for every configured model. "
                "Remaining work was not executed and is not scored as a pass."
            )
        last_quota: QuotaExhausted | None = None
        tried: set[str] = set()
        while True:
            pending = [name for name in self._candidates(model) if name not in tried]
            if not pending:
                break
            candidate = pending[0]
            tried.add(candidate)
            if candidate != model:
                self.usage.fallbacks.append({"from": model, "to": candidate, "reason": "daily_quota"})
                logger.warning("Falling back from %s to %s", model, candidate)
            try:
                return await self._attempt_model(messages, candidate, temperature, max_tokens)
            except QuotaExhausted as exc:
                last_quota = exc
                self._exhausted_models.add(candidate)
                await self._load_models()
        self.usage.quota_exhausted = True
        raise last_quota or QuotaExhausted(
            "Daily token quota is exhausted for every configured model. "
            "Remaining work was not executed and is not scored as a pass."
        )

    def _candidates(self, model: str) -> list[str]:
        return model_chain(model, self.settings.fallback_models, self._exhausted_models, self._available_models)

    async def _attempt_model(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        waited = 0.0
        last: Exception | None = None
        for attempt in range(2):
            try:
                if self.settings.llm_provider == "ollama":
                    return await self._ollama(messages, model, temperature)
                return await self._groq_complete(messages, model, temperature, max_tokens)
            except BudgetExceeded:
                raise
            except QuotaExhausted:
                raise
            except Exception as exc:
                last = exc
                if _daily_limit(exc):
                    raise QuotaExhausted(
                        f"Daily token quota is exhausted for {model}. "
                        "Remaining work was not executed and is not scored as a pass."
                    ) from exc
                if _json_budget_error(exc) and attempt == 0:
                    max_tokens = min(max_tokens * 2, 4000)
                if not _temporary_retry(exc) or attempt == 1:
                    break
                wait = min(_retry_delay(exc, 1.0), 10.0 - waited)
                if wait <= 0:
                    break
                logger.warning("Temporary rate limit for %s; waiting %.1fs", model, wait)
                await asyncio.sleep(wait)
                waited += wait
        raise ForgeError(_friendly_model_error(last)) from last

    async def _groq_complete(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        if self._groq is None:
            from groq import AsyncGroq

            self._groq = AsyncGroq(api_key=self.settings.groq_api_key, timeout=90.0, max_retries=0)
        kwargs: dict[str, Any] = {}
        if "gpt-oss" in model:
            # Reasoning tokens count against the completion cap and can exhaust it
            # before the required JSON object is written.
            kwargs["reasoning_effort"] = "low"
        response = await self._groq.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            **kwargs,
        )
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return content, prompt_tokens, completion_tokens

    async def _load_models(self) -> None:
        if self._models_checked or self.settings.llm_provider != "groq" or not self.settings.groq_api_key:
            self._models_checked = True
            return
        self._models_checked = True
        try:
            if self._http is None:
                self._http = httpx.AsyncClient(timeout=20.0)
            response = await self._http.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
            )
            response.raise_for_status()
            self._available_models = {item["id"] for item in response.json().get("data", []) if item.get("id")}
        except Exception as exc:
            logger.warning("Could not list models; fallbacks will be tried once (%s)", exc)

    async def _ollama(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
    ) -> tuple[str, int, int]:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=120.0)
        response = await self._http.post(
            f"{self.settings.ollama_base_url}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {"temperature": temperature},
            },
        )
        response.raise_for_status()
        body = response.json()
        content = (body.get("message") or {}).get("content") or ""
        prompt_tokens = int(body.get("prompt_eval_count") or 0)
        completion_tokens = int(body.get("eval_count") or 0)
        return content, prompt_tokens, completion_tokens


def model_chain(primary: str, fallbacks: list[str], exhausted: set[str], available: set[str] | None) -> list[str]:
    chain: list[str] = []
    for name in [primary, *fallbacks]:
        if not name or name in chain or name in exhausted:
            continue
        if available is not None and name not in available:
            continue
        chain.append(name)
    return chain


def _daily_limit(exc: Exception) -> bool:
    text = str(exc).lower()
    return "tokens per day" in text or "tpd" in text


def _retry_delay(exc: Exception, fallback: float) -> float:
    match = re.search(r"try again in ([0-9]+(?:\.[0-9]+)?)(ms|s)\b", str(exc), flags=re.I)
    if match:
        seconds = float(match.group(1))
        if match.group(2).lower() == "ms":
            seconds /= 1000.0
        return min(seconds + 0.25, 10.0)
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    raw = headers.get("retry-after") if headers is not None and hasattr(headers, "get") else None
    if raw:
        try:
            return min(float(raw) + 0.25, 10.0)
        except ValueError:
            pass
    return min(fallback, 10.0)


def _json_budget_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "json_validate_failed" in text or "failed to generate json" in text


def _temporary_retry(exc: Exception) -> bool:
    if _json_budget_error(exc):
        return True
    status = getattr(exc, "status_code", None)
    if status in {408, 409, 429, 500, 502, 503, 504}:
        return True
    name = exc.__class__.__name__
    if name in {"RateLimitError", "APITimeoutError", "APIConnectionError", "ConnectError", "ReadTimeout"}:
        return True
    text = str(exc).lower()
    return "rate limit" in text or "timed out" in text or "timeout" in text


def _friendly_model_error(exc: Exception | None) -> str:
    text = str(exc) if exc else "unknown model error"
    lowered = text.lower()
    if "model" in lowered and any(token in lowered for token in ("not found", "does not exist", "decommissioned", "access")):
        return (
            f"The model provider rejected the configured model: {text}. "
            "Update GENERATOR_MODEL or JUDGE_MODEL in .env to an id your account can call."
        )
    if "401" in text or "api key" in lowered or "invalid" in lowered and "key" in lowered:
        return f"The model provider rejected the API credentials: {text}"
    return f"Model request failed: {text}"
