"""Abstract LLM provider base class and factory (§1.2, §1.4)."""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Type, TypeVar

import yaml
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv

load_dotenv()

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """Abstract base for all LLM providers."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
        response_schema: Optional[Type[BaseModel]] = None,
    ) -> str:
        pass

    def generate_structured(
        self,
        prompt: str,
        system: Optional[str],
        response_model: Type[T],
        temperature: float = 0.0,
    ) -> T:
        """Generate and parse into a Pydantic model. Retry once on failure."""
        schema = response_model.model_json_schema()
        schema_str = json.dumps(schema)

        system_prompt = system or ""
        system_prompt += (
            f"\n\nYou must output valid JSON matching the following schema:\n{schema_str}"
        )

        try:
            response_text = self.generate(
                prompt, system_prompt, temperature, response_schema=response_model
            )
            return response_model.model_validate_json(response_text)
        except (ValidationError, Exception) as e:
            logger.warning(f"Failed to parse structured output, retrying once. Error: {e}")
            retry_prompt = (
                prompt
                + f"\n\nThe previous JSON output was invalid. "
                f"Ensure it conforms strictly to the schema. Error: {e}"
            )
            response_text = self.generate(
                retry_prompt, system_prompt, temperature, response_schema=response_model
            )
            return response_model.model_validate_json(response_text)

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        pass


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------
SUPPORTED_PROVIDERS = {
    # ── Default (Tokens.bd unified gateway & free cloud APIs) ──
    "tokens": "Tokens.bd unified AI gateway (TOKENS_API_KEY)",
    "groq":   "Groq cloud API (FREE, fast inference)",
    "nvidia": "NVIDIA NIM cloud API (FREE tier)",
    "ollama": "Ollama cloud API (Claude-based models)",
    # ── Optional ──
    "gemini": "Google Gemini API (optional)",
    "claude": "Anthropic Claude API (optional)",
}


def get_llm_provider(provider: str, model: str) -> LLMProvider:
    """Factory: instantiate the right LLM provider by name.

    Default providers:
        tokens → TokensProvider   (TOKENS_API_KEY, https://tokens.bd/v1)
        groq   → GroqProvider     (GROQ_API_KEY)
        nvidia → NvidiaProvider   (NVIDIA_API_KEY)
        ollama → OllamaProvider   (OLLAMA_API_KEY, cloud API)

    Optional providers:
        gemini → GeminiProvider   (GOOGLE_API_KEY)
        claude → ClaudeProvider   (ANTHROPIC_API_KEY)
    """
    name = provider.lower().strip()

    if name == "tokens":
        from bdlegal.llm.tokens import TokensProvider
        return TokensProvider(model)

    elif name == "groq":
        from bdlegal.llm.groq import GroqProvider
        return GroqProvider(model)

    elif name == "nvidia":
        from bdlegal.llm.nvidia import NvidiaProvider
        return NvidiaProvider(model)

    elif name == "ollama":
        from bdlegal.llm.ollama import OllamaProvider
        return OllamaProvider(model)

    elif name == "gemini":
        from bdlegal.llm.gemini import GeminiProvider
        return GeminiProvider(model)

    elif name == "claude":
        from bdlegal.llm.claude import ClaudeProvider
        return ClaudeProvider(model)

    else:
        supported = ", ".join(SUPPORTED_PROVIDERS.keys())
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. Supported: {supported}"
        )


_TASK_MODEL_KEYS = {
    "query_analyst": ("QUERY_ANALYST_MODEL", "query_analyst_model"),
    "reasoner": ("REASONER_MODEL", "reasoner_model"),
    "judge": ("JUDGE_MODEL", "judge_model"),
    "verifier": ("JUDGE_MODEL", "judge_model"),
}


def get_task_llm(task: str, default_model: str = "deepseek-ai/deepseek-v4.1-flash-1017") -> Optional[LLMProvider]:
    """Resolve provider and task-specific model from .env overrides and configs/default.yaml."""
    config_path = Path(__file__).resolve().parent.parent.parent.parent / "configs" / "default.yaml"
    if not config_path.exists():
        return None

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    llm_cfg = config.get("llm", {})

    provider_name = os.environ.get("LLM_PROVIDER") or llm_cfg.get("provider", "tokens")
    env_key, cfg_key = _TASK_MODEL_KEYS.get(task, ("REASONER_MODEL", "reasoner_model"))
    model_name = (
        os.environ.get(env_key)
        or llm_cfg.get(cfg_key)
        or llm_cfg.get("reasoner_model")
        or default_model
    )
    return get_llm_provider(provider_name, model_name)
