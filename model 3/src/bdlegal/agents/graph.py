"""Main LangGraph StateGraph wiring all agent nodes (§7.2).

Flow:
  START → query_analyst
    ├─ needs_clarification → clarify → END
    ├─ out_of_scope        → abstain → END
    └─ else → act_retriever (per act) → xref_walker → evidence_curator
        ├─ sufficient → reasoner
        ├─ insufficient & retrieval_iter < 2 → rewrite_query → act_retriever (loop)
        └─ insufficient & retrieval_iter ≥ 2 → abstain
  reasoner → verifier → trust_gate
    ├─ accept → finalize → END
    ├─ revise & regen_iter < 2 → reasoner (with feedback)
    └─ else → abstain → END
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from bdlegal.schema import (
    AgentState,
    FinalResponse,
    TraceEvent,
)
from .query_analyst import query_analyst
from .retrieve import act_retriever
from .walker import xref_walker
from .curator import evidence_curator
from .reasoner import reasoner
from .verifier import verifier
from .gate import trust_gate

DISCLAIMER = (
    "⚠️ This is legal information only, NOT legal advice. "
    "Consult a qualified lawyer for advice on your specific situation."
)

# Official page of each Act on the Laws of Bangladesh website, so a reader can
# check a cited section against the government text.
OFFICIAL_ACT_URLS = {
    "PENAL": "https://bdlaws.minlaw.gov.bd/act-details-11.html",
    "CRPC": "https://bdlaws.minlaw.gov.bd/act-details-75.html",
    "CPC": "https://bdlaws.minlaw.gov.bd/act-details-86.html",
    "ICT": "https://bdlaws.minlaw.gov.bd/act-details-950.html",
    "LABOUR": "https://bdlaws.minlaw.gov.bd/act-952.html",
    "COMPANIES": "https://bdlaws.minlaw.gov.bd/act-details-788.html",
    "CONST": "https://bdlaws.minlaw.gov.bd/act-details-367.html",
}


# ---------------------------------------------------------------------------
# Terminal nodes
# ---------------------------------------------------------------------------
def clarify(state: AgentState) -> dict[str, Any]:
    """Ask the user a clarifying question."""
    plan = state.get("plan")
    question = plan.clarification_question if plan else "Could you clarify your question?"
    return {
        "final": FinalResponse(
            answer_text=question,
            citations=[],
            decision="abstain",
            disclaimer=DISCLAIMER,
            trace_id=state.get("session_id", ""),
        ),
        "trace": [
            TraceEvent(
                node="clarify",
                inputs_summary="needs_clarification=True",
                outputs_summary=f"question={question[:80]}",
                latency_ms=0,
            )
        ],
    }


def abstain(state: AgentState) -> dict[str, Any]:
    """Refuse to answer with an explanation."""
    plan = state.get("plan")
    reason = "Insufficient evidence to provide a reliable answer."
    if plan and plan.out_of_scope:
        reason = plan.out_of_scope_reason or "This question is outside the scope of the covered statutes."
    verification = state.get("verification")
    if verification and verification.feedback:
        reason = verification.feedback

    answer = (
        f"I'm unable to answer this question. Reason: {reason}\n\n"
        "Please consult a qualified lawyer or visit the official Bangladesh Law portal."
    )
    return {
        "final": FinalResponse(
            answer_text=answer,
            citations=[],
            decision="abstain",
            disclaimer=DISCLAIMER,
            trace_id=state.get("session_id", ""),
        ),
        "trace": [
            TraceEvent(
                node="abstain",
                inputs_summary=f"reason={reason[:80]}",
                outputs_summary="abstained",
                latency_ms=0,
            )
        ],
    }


def finalize(state: AgentState) -> dict[str, Any]:
    """Render the final answer with citations and disclaimer."""
    draft = state.get("draft")
    ledger = state.get("ledger", [])
    session_id = state.get("session_id", str(uuid.uuid4()))

    answer_text = draft.answer_text if draft else "No answer generated."
    citations = []
    for ev in ledger:
        citations.append({
            "eid": ev.eid,
            "law": f"{ev.section_label_en}",
            "law_bn": f"{ev.section_label_bn}",
            "text_snippet": ev.text_orig[:200],
            "text_orig": ev.text_orig,
            "text_trans": ev.text_trans,
            "orig_lang": ev.orig_lang,
            "translation_risk": ev.translation_risk,
            "act_code": ev.act_code,
            "source_url": OFFICIAL_ACT_URLS.get(ev.act_code),
        })

    # Mark statements relying on translated text
    high_risk_eids = [ev.eid for ev in ledger if ev.translation_risk > 0.5]
    if high_risk_eids:
        answer_text += (
            f"\n\n⚠️ Note: Evidence {', '.join(high_risk_eids)} relies on "
            "machine-translated text and may contain inaccuracies."
        )

    # Save trace
    trace = state.get("trace", [])
    traces_dir = Path("traces")
    traces_dir.mkdir(exist_ok=True)
    trace_path = traces_dir / f"{session_id}.json"
    try:
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(
                [t.model_dump() if hasattr(t, "model_dump") else t for t in trace],
                f,
                ensure_ascii=False,
                indent=2,
            )
    except Exception:
        pass

    return {
        "final": FinalResponse(
            answer_text=answer_text,
            citations=citations,
            decision="accept",
            disclaimer=DISCLAIMER,
            trace_id=session_id,
        ),
        "trace": [
            TraceEvent(
                node="finalize",
                inputs_summary=f"draft_len={len(answer_text)}, citations={len(citations)}",
                outputs_summary="finalized",
                latency_ms=0,
            )
        ],
    }


def rewrite_query(state: AgentState) -> dict[str, Any]:
    """Rewrite the query for another retrieval attempt."""
    retrieval_iter = state.get("retrieval_iter", 0) + 1
    return {
        "retrieval_iter": retrieval_iter,
        "trace": [
            TraceEvent(
                node="rewrite_query",
                inputs_summary=f"iter={retrieval_iter}",
                outputs_summary="rewritten",
                latency_ms=0,
            )
        ],
    }


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------
def route_after_analyst(state: AgentState) -> str:
    """Route based on query_analyst output."""
    plan = state.get("plan")
    if not plan:
        return "abstain"
    if plan.needs_clarification:
        return "clarify"
    if plan.out_of_scope:
        return "abstain"
    return "act_retriever"


def route_after_curator(state: AgentState) -> str:
    """Route based on evidence sufficiency."""
    ledger = state.get("ledger", [])
    retrieval_iter = state.get("retrieval_iter", 0)

    if not ledger:
        if retrieval_iter < 2:
            return "rewrite_query"
        return "abstain"
    return "reasoner"


def route_after_gate(state: AgentState) -> str:
    """Route based on trust gate decision."""
    verification = state.get("verification")
    if not verification:
        return "abstain"
    regen_iter = state.get("regen_iter", 0)

    if verification.decision == "accept":
        return "finalize"
    elif verification.decision == "revise" and regen_iter < 2:
        return "reasoner"
    else:
        return "abstain"


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
builder = StateGraph(AgentState)

# Add all nodes
builder.add_node("query_analyst", query_analyst)
builder.add_node("act_retriever", act_retriever)
builder.add_node("xref_walker", xref_walker)
builder.add_node("evidence_curator", evidence_curator)
builder.add_node("reasoner", reasoner)
builder.add_node("verifier", verifier)
builder.add_node("trust_gate", trust_gate)
builder.add_node("clarify", clarify)
builder.add_node("abstain", abstain)
builder.add_node("finalize", finalize)
builder.add_node("rewrite_query", rewrite_query)

# Wire edges
builder.add_edge(START, "query_analyst")
builder.add_conditional_edges(
    "query_analyst",
    route_after_analyst,
    {"clarify": "clarify", "abstain": "abstain", "act_retriever": "act_retriever"},
)
builder.add_edge("act_retriever", "xref_walker")
builder.add_edge("xref_walker", "evidence_curator")
builder.add_conditional_edges(
    "evidence_curator",
    route_after_curator,
    {"reasoner": "reasoner", "rewrite_query": "rewrite_query", "abstain": "abstain"},
)
builder.add_edge("rewrite_query", "act_retriever")  # loop back
builder.add_edge("reasoner", "verifier")
builder.add_edge("verifier", "trust_gate")
builder.add_conditional_edges(
    "trust_gate",
    route_after_gate,
    {"finalize": "finalize", "reasoner": "reasoner", "abstain": "abstain"},
)

# Terminal edges
builder.add_edge("clarify", END)
builder.add_edge("abstain", END)
builder.add_edge("finalize", END)

# Compile
graph = builder.compile()
