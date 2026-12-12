"""query_analyst node — Detect language, route, decompose (§7.3.1)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from bdlegal.schema import AgentState, QueryPlan, TraceEvent
from bdlegal.llm.base import get_llm_provider


def _load_prompt() -> str:
    """Load the query_analyst.md prompt template."""
    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "query_analyst.md"
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8")
    return ""


ACT_KEYWORDS: dict[str, list[str]] = {
    "CONST": ["constitution", "সংবিধান", "অনুচ্ছেদ", "article", "fundamental rights"],
    "CPC": ["civil procedure", "দেওয়ানী", "decree", "suit", "order", "CPC"],
    "CRPC": ["criminal procedure", "ফৌজদারী", "FIR", "bail", "arrest", "CrPC", "cognizable"],
    "COMPANIES": ["company", "companies", "কোম্পানি", "director", "shareholder", "winding up"],
    "ICT": ["information technology", "cyber", "তথ্য ও যোগাযোগ", "ICT", "digital"],
    "LABOUR": ["labour", "labor", "worker", "শ্রম", "শ্রমিক", "wage", "factory", "trade union"],
    "PENAL": ["penal", "punishment", "দণ্ডবিধি", "offence", "murder", "theft", "section 302", "section 420"],
}


def _detect_language(text: str) -> str:
    """Detect whether query is bn, en, or mixed."""
    bn_chars = len(re.findall(r"[\u0980-\u09FF]", text))
    en_chars = len(re.findall(r"[a-zA-Z]", text))
    total = bn_chars + en_chars
    if total == 0:
        return "en"
    bn_ratio = bn_chars / total
    if bn_ratio > 0.7:
        return "bn"
    elif bn_ratio < 0.3:
        return "en"
    return "mixed"


def _route_to_acts(query: str) -> list[str]:
    """Heuristic routing based on keywords."""
    query_lower = query.lower()
    matched = []
    for act_code, keywords in ACT_KEYWORDS.items():
        if any(kw in query_lower for kw in keywords):
            matched.append(act_code)
    if not matched:
        matched = ["PENAL", "CRPC"]  # default broad search
    return matched


def _memory_block(state: AgentState) -> str:
    """Memory context from the web app, clearly marked as non-evidence."""
    parts = []
    if state.get("conversation_summary"):
        parts.append(f"Summary of earlier turns in this chat:\n{state['conversation_summary']}")
    if state.get("user_memory"):
        parts.append(f"Known facts about the user:\n{state['user_memory']}")
    if state.get("past_context"):
        parts.append(f"Related earlier chats of this user:\n{state['past_context']}")
    if not parts:
        return ""
    return (
        "\n\nBackground context (use only to understand and rewrite the question; "
        "it is NOT legal evidence):\n" + "\n\n".join(parts)
    )


_FOLLOW_UP = re.compile(
    r"\b(it|this|that|these|those|they|them|same|above|he|she|his|her|him)\b|"
    r"^\s*(what|and|but|how)\s+(if|about)\b|\bin that case\b|\bthe (person|accused|offender)\b|"
    r"এটা|এটি|এর|সেটা|সেটি|তার|তাদের|এই ক্ষেত্রে|উপরের|সে ক্ষেত্রে",
    re.IGNORECASE,
)


def _heuristic_standalone(user_query: str, history: list) -> str:
    """Without an LLM, attach the previous question to a short follow-up."""
    if not history or len(user_query.split()) > 14 or not _FOLLOW_UP.search(user_query):
        return user_query
    previous = next((m.content for m in reversed(history) if m.role == "user"), None)
    if not previous:
        return user_query
    return f"{previous} {user_query}"


def query_analyst(state: AgentState) -> dict[str, Any]:
    """Analyze the user query and produce a QueryPlan."""
    t0 = time.time()
    user_query = state.get("user_query", "")
    history = state.get("history", [])

    # Detect language
    lang = _detect_language(user_query)

    # Route to acts
    target_acts = _route_to_acts(user_query)

    # Check out-of-scope
    out_of_scope = False
    out_of_scope_reason = None
    oos_patterns = [
        r"case\s+law", r"court\s+decision", r"judgment", r"রায়",
        r"personal\s+advice", r"my\s+case", r"আমার\s+মামলা",
    ]
    for pat in oos_patterns:
        if re.search(pat, user_query, re.IGNORECASE):
            out_of_scope = True
            out_of_scope_reason = "This question appears to be about case law or personal legal advice, which is outside the scope of this system."
            break

    # Try to use LLM for structured analysis if available
    try:
        from bdlegal.llm.base import get_task_llm

        provider = get_task_llm("query_analyst")
        if provider is not None:
            prompt_template = _load_prompt()
            if prompt_template:
                prompt = prompt_template.replace("{act_list_with_codes}", str(list(ACT_KEYWORDS.keys())))
                prompt += _memory_block(state)
                prompt += f"\n\nConversation history: {json.dumps([m.model_dump() for m in history[-12:]] if history else [], ensure_ascii=False)}"
                prompt += f"\n\nUser query: {user_query}"
                prompt += "\n\nReturn JSON only."

                plan = provider.generate_structured(
                    prompt=prompt,
                    system="You are a legal question router for Bangladeshi law.",
                    response_model=QueryPlan,
                    temperature=0.0,
                )
                latency = (time.time() - t0) * 1000
                return {
                    "plan": plan,
                    "trace": [
                        TraceEvent(
                            node="query_analyst",
                            inputs_summary=f"query={user_query[:80]}",
                            outputs_summary=f"acts={plan.target_acts}, lang={plan.lang}",
                            latency_ms=latency,
                        )
                    ],
                }
    except Exception:
        pass  # Fall back to heuristic

    # Heuristic fallback
    standalone = _heuristic_standalone(user_query, history)
    if standalone != user_query:
        target_acts = _route_to_acts(standalone)
    plan = QueryPlan(
        lang=lang,
        standalone_query=standalone,
        sub_questions=[standalone],
        target_acts=target_acts,
        needs_clarification=False,
        out_of_scope=out_of_scope,
        out_of_scope_reason=out_of_scope_reason,
    )

    latency = (time.time() - t0) * 1000
    return {
        "plan": plan,
        "trace": [
            TraceEvent(
                node="query_analyst",
                inputs_summary=f"query={user_query[:80]}",
                outputs_summary=f"acts={target_acts}, lang={lang}, oos={out_of_scope}",
                latency_ms=latency,
            )
        ],
    }
