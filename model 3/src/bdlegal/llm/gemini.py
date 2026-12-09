"""Google Gemini LLM provider using REST API with httpx."""

from __future__ import annotations

import json
import os
from typing import Optional, Type

import httpx
from pydantic import BaseModel

from bdlegal.llm.base import LLMProvider


class GeminiProvider(LLMProvider):
    """Google Gemini cloud API provider via direct REST API."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, model: str = "gemini-3.8-flash"):
        self.model_name = model
        self.api_key = os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY environment variable is required")

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
        response_schema: Optional[Type[BaseModel]] = None,
    ) -> str:
        url = f"{self.BASE_URL}/{self.model_name}:generateContent?key={self.api_key}"

        contents = []
        if system:
            contents.append({"role": "user", "parts": [{"text": f"System instruction: {system}"}]})
            contents.append({"role": "model", "parts": [{"text": "Understood."}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload: dict = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
            },
        }

        if response_schema:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        with httpx.Client(timeout=60.0) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return ""
            parts = candidates[0].get("content", {}).get("parts", [])
            return parts[0].get("text", "") if parts else ""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) * 4 // 3
