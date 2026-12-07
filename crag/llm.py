import json
import os
import re
import time
from typing import Any, Callable, Dict, Optional, TypeVar

from dotenv import load_dotenv

from crag.telemetry import record_llm_usage

load_dotenv()

_T = TypeVar("_T")


def _is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate_limit" in msg or "rate limit" in msg or "too many requests" in msg or "resource_exhausted" in msg


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Extract and parse JSON from raw LLM text or fenced markdown."""
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    if not cleaned.startswith("{"):
        brace_match = re.search(r"\{[\s\S]*\}", cleaned)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


class LLMClient:
    """
    Unified free-tier cloud LLM client supporting Groq (GPT OSS 120B / 20B) and Gemini.
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        fast: bool = False,
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
    ):
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

        if provider is None:
            if os.getenv("GROQ_API_KEY"):
                provider = "groq"
            elif os.getenv("GEMINI_API_KEY"):
                provider = "gemini"
            else:
                raise EnvironmentError(
                    "Set GROQ_API_KEY or GEMINI_API_KEY in your .env file."
                )

        self.provider = provider.lower()
        if self.provider == "groq":
            from groq import Groq

            self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            default_model = (
                os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
                if fast
                else os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
            )
            self.model = model or default_model
        elif self.provider == "gemini":
            from google import genai

            self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
            self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def _call_with_retry(self, fn: Callable[[], _T]) -> _T:
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                if attempt >= self.max_retries or not _is_rate_limit_error(exc):
                    raise
                delay = self.retry_backoff * (2 ** attempt)
                if delay > 0:
                    time.sleep(delay)
        raise RuntimeError("Unreachable retry loop exit")

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        if self.provider == "groq":
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if self.model.startswith("openai/gpt-oss"):
                kwargs["reasoning_effort"] = "low"

            def _call_groq():
                t0 = time.perf_counter()
                resp = self.client.chat.completions.create(**kwargs)
                return resp, (time.perf_counter() - t0) * 1000.0

            resp, latency_ms = self._call_with_retry(_call_groq)
            usage = getattr(resp, "usage", None)
            record_llm_usage(
                model=self.model,
                prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
                latency_ms=latency_ms,
            )
            return resp.choices[0].message.content or ""

        from google.genai import types

        def _call_gemini():
            t0 = time.perf_counter()
            resp = self.client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self.temperature,
                ),
            )
            return resp, (time.perf_counter() - t0) * 1000.0

        resp, latency_ms = self._call_with_retry(_call_gemini)
        umeta = getattr(resp, "usage_metadata", None)
        record_llm_usage(
            model=self.model,
            prompt_tokens=int(getattr(umeta, "prompt_token_count", 0) or 0),
            completion_tokens=int(getattr(umeta, "candidates_token_count", 0) or 0),
            total_tokens=int(getattr(umeta, "total_token_count", 0) or 0),
            latency_ms=latency_ms,
        )
        return resp.text or ""

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        if self.provider == "groq":
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "temperature": self.temperature,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if self.model.startswith("openai/gpt-oss"):
                    kwargs["reasoning_effort"] = "low"

                def _call_groq_json():
                    t0 = time.perf_counter()
                    resp = self.client.chat.completions.create(**kwargs)
                    return resp, (time.perf_counter() - t0) * 1000.0

                resp, latency_ms = self._call_with_retry(_call_groq_json)
                usage = getattr(resp, "usage", None)
                record_llm_usage(
                    model=self.model,
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
                    latency_ms=latency_ms,
                )
                raw = resp.choices[0].message.content or "{}"
                return _extract_json_block(raw)
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    raise
                raw = self.generate_text(
                    system_prompt + "\nRespond with ONLY valid JSON, no extra prose.",
                    user_prompt,
                )
                return _extract_json_block(raw)

        from google.genai import types

        def _call_gemini_json():
            t0 = time.perf_counter()
            resp = self.client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self.temperature,
                    response_mime_type="application/json",
                ),
            )
            return resp, (time.perf_counter() - t0) * 1000.0

        resp, latency_ms = self._call_with_retry(_call_gemini_json)
        umeta = getattr(resp, "usage_metadata", None)
        record_llm_usage(
            model=self.model,
            prompt_tokens=int(getattr(umeta, "prompt_token_count", 0) or 0),
            completion_tokens=int(getattr(umeta, "candidates_token_count", 0) or 0),
            total_tokens=int(getattr(umeta, "total_token_count", 0) or 0),
            latency_ms=latency_ms,
        )
        return _extract_json_block(resp.text or "{}")
