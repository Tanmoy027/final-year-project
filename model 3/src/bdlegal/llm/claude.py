"""Anthropic Claude LLM provider (optional)."""

from __future__ import annotations

import json
import os
from typing import Optional, Type

import httpx
from pydantic import BaseModel

from bdlegal.llm.base import LLMProvider


class ClaudeProvider(LLMProvider):
    """Anthropic Claude API provider (optional)."""

    BASE_URL = "https://api.anthropic.com/v1"

    def __init__(self, model: str = "claude-3-5-sonnet-20241022"):
        self.model = model
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required")

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
        response_schema: Optional[Type[BaseModel]] = None,
    ) -> str:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

        messages = [{"role": "user", "content": prompt}]

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 4096,
        }

        if system:
            payload["system"] = system

        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                f"{self.BASE_URL}/messages",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return data["content"][0]["text"]

    def count_tokens(self, text: str) -> int:
        return len(text.split()) * 4 // 3
