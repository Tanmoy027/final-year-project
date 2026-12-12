"""
Single place where System B talks to the LLM provider.

All three agents (Advocate A, Advocate B, Judge) go through `chat()`.
The provider is OpenAI-compatible (tokens.bd), so we use the `openai` SDK
with a custom base_url. Model names come from .env so they can be changed
without touching code.
"""

import os
import re

from dotenv import load_dotenv
from openai import OpenAI

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_ROOT, ".env"), override=True)  # .env wins over old OS variables

# Fallbacks if a model is not set in .env
DEFAULT_MODELS = {
    "advocate_a": "z-ai/glm-5.3-flash",
    "advocate_b": "minimax-m3.1-flash",
    "judge": "deepseek-ai/deepseek-v4.1-flash-1017",
}

_ENV_KEYS = {
    "advocate_a": "ADVOCATE_A_MODEL",
    "advocate_b": "ADVOCATE_B_MODEL",
    "judge": "JUDGE_MODEL",
}

_client = None


def get_provider() -> str:
    return os.getenv("LLM_PROVIDER", "tokens").strip().lower()


def get_model(role: str) -> str:
    """Return the model name for a role: 'advocate_a', 'advocate_b' or 'judge'."""
    env_key = _ENV_KEYS.get(role)
    value = os.getenv(env_key, "").strip() if env_key else ""
    return value or DEFAULT_MODELS[role]


def get_base_url() -> str:
    return os.getenv("TOKENS_BASE_URL", "https://tokens.bd/v1").strip()


def get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("TOKENS_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "TOKENS_API_KEY is not set. Add it to model 2/legal-ai/.env"
            )
        _client = OpenAI(base_url=get_base_url(), api_key=api_key, timeout=180)
    return _client


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _clean(text: str) -> str:
    """Remove hidden reasoning blocks some models (DeepSeek/GLM/MiniMax) emit."""
    text = _THINK_RE.sub("", text or "")
    # An unclosed <think> at the start means the model only produced reasoning
    if text.lstrip().lower().startswith("<think>"):
        text = text.split("</think>")[-1]
    return text.strip()


def chat(role: str, user_prompt: str, system_prompt: str = None,
         temperature: float = 0.3, max_tokens: int = 2048) -> str:
    """Send one chat request for the given role and return the reply text."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    # Reasoning models (DeepSeek, GLM, MiniMax) spend part of max_tokens on
    # hidden "thinking" before writing the answer. If the budget runs out
    # before the answer is written, retry once with a bigger budget.
    budget = max_tokens
    for attempt in range(2):
        resp = get_client().chat.completions.create(
            model=get_model(role),
            messages=messages,
            temperature=temperature,
            max_tokens=budget,
        )
        choice = resp.choices[0]
        content = _clean(choice.message.content or "")
        if content and choice.finish_reason != "length":
            return content
        if content and attempt == 1:
            return content  # partial answer is better than nothing
        budget *= 2

    if content:
        return content
    raise RuntimeError(
        f"{get_model(role)} returned no answer (it used the whole token budget "
        f"on reasoning). Try increasing max_tokens."
    )


def adk_model(role: str):
    """
    Model object for the (optional) Google ADK LlmAgent definitions.
    Routes ADK through LiteLLM to the same OpenAI-compatible endpoint.
    Falls back to a plain model string if LiteLLM support is unavailable.
    """
    name = get_model(role)
    try:
        from google.adk.models.lite_llm import LiteLlm
        return LiteLlm(
            model=f"openai/{name}",
            api_base=get_base_url(),
            api_key=os.getenv("TOKENS_API_KEY", ""),
        )
    except Exception:
        return f"openai/{name}"
