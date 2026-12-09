"""Tokens.bd cloud API provider (OpenAI-compatible endpoint)."""

from __future__ import annotations

import os
from typing import Optional, Type

import httpx
from pydantic import BaseModel

from bdlegal.llm.base import LLMProvider


def _strip_json_fences(text: str) -> str:
    """Strip optional ```json ... ``` markdown code fences from model output."""
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


class TokensProvider(LLMProvider):
    """Tokens.bd unified AI gateway provider."""

    def __init__(self, model: str = "deepseek-ai/deepseek-v4.1-flash-1017"):
        self.model = model
        self.api_key = os.environ.get("TOKENS_API_KEY", "")
        self.base_url = os.environ.get(
            "TOKENS_BASE_URL", "https://tokens.bd/v1"
        ).rstrip("/")
        if not self.api_key:
            raise ValueError("TOKENS_API_KEY environment variable is required")

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
        response_schema: Optional[Type[BaseModel]] = None,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 4096,
        }

        if response_schema:
            payload["response_format"] = {"type": "json_object"}

        with httpx.Client(timeout=90.0) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            return _strip_json_fences(content) if response_schema else content

    def count_tokens(self, text: str) -> int:
        return len(text.split()) * 4 // 3
