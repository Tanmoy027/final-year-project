"""Ollama cloud API provider — connects via API key (not local)."""

from __future__ import annotations

import json
import os
from typing import Optional, Type

import httpx
from pydantic import BaseModel

from bdlegal.llm.base import LLMProvider


class OllamaProvider(LLMProvider):
    """Ollama cloud API provider — uses API key, NOT local.

    Connects to Ollama's hosted API endpoint at https://ollama.com/v1.
    """

    def __init__(self, model: str = "gemma4:31b-cloud"):
        self.model = model
        self.api_key = os.environ.get("OLLAMA_API_KEY", "")
        self.base_url = os.environ.get(
            "OLLAMA_BASE_URL", "https://ollama.com/v1"
        )
        if not self.api_key:
            raise ValueError("OLLAMA_API_KEY environment variable is required")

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

        with httpx.Client(timeout=60.0) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]

    def count_tokens(self, text: str) -> int:
        return len(text.split()) * 4 // 3
