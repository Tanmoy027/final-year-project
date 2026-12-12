"""reasoner node — Generate answer with evidence citations (§7.3.5)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import yaml

from bdlegal.schema import AgentState, Claim, DraftAnswer, TraceEvent


LLM_UNAVAILABLE_PREFIX = "llm_unavailable: "


def _describe_llm_error(exc: Exception) -> str:
    """Turn a provider exception into a short, readable reason."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status in (401, 403):
        return (
            "the AI model service refused the request (status "
            f"{status}). The API key, plan or wallet balance needs attention."
        )
    if status == 429:
        return "the AI model service is rate-limiting requests. Please wait a moment and try again."
    if status is not None:
        return f"the AI model service returned an error (status {status}). Please try again later."
    return "the AI model service could not be reached. Please check the connection and try again."


def _load_prompt() -> str:
    """Load the reasoner.md prompt template."""
    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "reasoner.md"
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8")
    return ""


def reasoner(state: AgentState) -> dict[str, Any]:
    """Generate an answer using ONLY the evidence ledger."""
    t0 = time.time()
    ledger = state.get("ledger", [])
    plan = state.get("plan")
    verification = state.get("verification")
    regen_iter = state.get("regen_iter", 0)
    user_query = state.get("user_query", "")

    user_lang = "en"
    if plan and hasattr(plan, "lang"):
        user_lang = plan.lang

    # Build evidence context for the LLM
    evidence_text = ""
    for ev in ledger:
        evidence_text += f"\n[{ev.eid}] {ev.section_label_en} / {ev.section_label_bn}\n"
        evidence_text += f"  Official text ({ev.orig_lang}): {ev.text_orig[:500]}\n"
        evidence_text += f"  Translated text: {ev.text_trans[:500]}\n"
        evidence_text += f"  Translation risk: {ev.translation_risk:.2f}\n"

    # Build prompt
    prompt_template = _load_prompt()
    prompt = prompt_template.replace("{user_lang}", user_lang) if prompt_template else ""
    standalone = getattr(plan, "standalone_query", "") if plan else ""
    if state.get("user_memory"):
        prompt += (
            "\n\nAbout the user (use only to adapt wording and level of detail; this is NOT "
            f"evidence and must never be cited):\n{state['user_memory']}"
        )
    if standalone and standalone.strip() != user_query.strip():
        prompt += f"\n\nQuestion: {standalone}\n(User's exact words: {user_query})"
    else:
        prompt += f"\n\nQuestion: {user_query}"
    prompt += f"\n\nEvidence:\n{evidence_text}"

    # Add revision feedback if this is a regeneration
    if verification and hasattr(verification, "feedback") and verification.feedback:
        prompt += f"\n\nPrevious attempt was rejected. Feedback: {verification.feedback}"
        prompt += "\nPlease revise your answer accordingly."

    # Try LLM generation
    draft = None
    try:
        from bdlegal.llm.base import get_task_llm

        provider = get_task_llm("reasoner")
        if provider is not None:
            response = provider.generate(
                prompt=prompt,
                system="You are a Bangladeshi law expert. Answer using ONLY the provided evidence.",
                temperature=0.0,
            )

            # Clean markdown code blocks if present
            clean_resp = response.strip()
            if clean_resp.startswith("```json"):
                clean_resp = clean_resp[7:]
            if clean_resp.startswith("```"):
                clean_resp = clean_resp[3:]
            if clean_resp.endswith("```"):
                clean_resp = clean_resp[:-3]
            clean_resp = clean_resp.strip()

            draft = None
            # Try to parse as JSON dict with answer_text or answer
            try:
                data = json.loads(clean_resp)
                if isinstance(data, dict):
                    ans_text = data.get("answer_text") or data.get("answer") or ""
                    if ans_text:
                        parsed_claims = []
                        if "claims" in data and isinstance(data["claims"], list):
                            for c in data["claims"]:
                                if isinstance(c, dict) and "text" in c:
                                    parsed_claims.append(Claim(**c))
                        if not parsed_claims:
                            for line in ans_text.split("\n"):
                                line = line.strip()
                                eids = [f"E{m}" for m in re.findall(r"\[E(\d+)\]", line)]
                                if eids:
                                    parsed_claims.append(Claim(text=line, evidence_ids=list(dict.fromkeys(eids))))
                        if not parsed_claims:
                            all_eids = [f"E{m}" for m in re.findall(r"\[E(\d+)\]", ans_text)]
                            if all_eids:
                                parsed_claims.append(Claim(text=ans_text[:300], evidence_ids=list(dict.fromkeys(all_eids))))
                        draft = DraftAnswer(
                            answer_text=ans_text,
                            claims=parsed_claims,
                            caveats=data.get("caveats", []),
                        )
            except Exception:
                pass

            if not draft:
                # Fallback: treat response as raw text answer
                claims = []
                for line in response.split("\n"):
                    line = line.strip()
                    eids = [f"E{m}" for m in re.findall(r"\[E(\d+)\]", line)]
                    if eids:
                        claims.append(Claim(text=line, evidence_ids=list(dict.fromkeys(eids))))
                if not claims:
                    all_eids = [f"E{m}" for m in re.findall(r"\[E(\d+)\]", response)]
                    if all_eids:
                        claims.append(Claim(text=response[:300], evidence_ids=list(dict.fromkeys(all_eids))))
                    else:
                        for ev in ledger:
                            claims.append(Claim(text=f"Based on {ev.section_label_en}", evidence_ids=[ev.eid]))
                draft = DraftAnswer(
                    answer_text=response,
                    claims=claims,
                    caveats=[],
                )
    except Exception as exc:
        # The language model could not be reached. Pasting raw statute text here would
        # ignore the user's language and skip real reasoning, so leave the draft empty
        # and let the verifier withhold the answer with a clear reason.
        draft = DraftAnswer(
            answer_text="",
            claims=[],
            caveats=[f"{LLM_UNAVAILABLE_PREFIX}{_describe_llm_error(exc)}"],
        )
    if draft is None:  # no provider configured
        draft = DraftAnswer(
            answer_text="",
            claims=[],
            caveats=[f"{LLM_UNAVAILABLE_PREFIX}no AI model is configured (configs/default.yaml is missing)."],
        )

    latency = (time.time() - t0) * 1000
    return {
        "draft": draft,
        "regen_iter": regen_iter + 1,
        "trace": [
            TraceEvent(
                node="reasoner",
                inputs_summary=f"ledger={len(ledger)}, regen={regen_iter}",
                outputs_summary=f"draft_len={len(draft.answer_text)}, claims={len(draft.claims)}",
                latency_ms=latency,
            )
        ],
    }
