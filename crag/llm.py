import json
import os
import re
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Extract and parse JSON from raw LLM text or fenced markdown."""
    cleaned = text.strip()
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
    ):
        self.temperature = temperature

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
            resp = self.client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""

        from google.genai import types

        resp = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.temperature,
            ),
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
                resp = self.client.chat.completions.create(**kwargs)
                raw = resp.choices[0].message.content or "{}"
                return _extract_json_block(raw)
            except Exception:
                raw = self.generate_text(
                    system_prompt + "\nRespond with ONLY valid JSON, no extra prose.",
                    user_prompt,
                )
                return _extract_json_block(raw)

        from google.genai import types

        resp = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.temperature,
                response_mime_type="application/json",
            ),
        )
        return _extract_json_block(resp.text or "{}")
