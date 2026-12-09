"""trust_gate node — Accept / revise / abstain decision (§7.3.7, §7.4)."""

from __future__ import annotations

import time
from typing import Any

from bdlegal.schema import AgentState, TraceEvent


def trust_gate(state: AgentState) -> dict[str, Any]:
    """Apply the trust gate: hard rules + trust score threshold."""
    t0 = time.time()
    verification = state.get("verification")

    if not verification:
        return {
            "verification": None,
            "trace": [
                TraceEvent(
                    node="trust_gate",
                    inputs_summary="no verification",
                    outputs_summary="abstain (no verification)",
                    latency_ms=0,
                )
            ],
        }

    # The verifier already computed the decision. The gate enforces hard rules.
    decision = verification.decision

    # Hard rules (§7.4): override to never accept if checks fail
    if not verification.ids_valid:
        decision = "revise"
        verification_updated = verification.model_copy(
            update={"decision": decision, "feedback": "Invalid evidence IDs referenced."}
        )
    elif not verification.corpus_refs_valid:
        decision = "revise"
        verification_updated = verification.model_copy(
            update={"decision": decision, "feedback": "Section numbers in answer not in evidence ledger."}
        )
    elif "CONTRADICTED" in verification.claim_labels:
        decision = "revise"
        verification_updated = verification.model_copy(
            update={"decision": decision, "feedback": "Some claims are contradicted by evidence."}
        )
    else:
        verification_updated = verification

    latency = (time.time() - t0) * 1000
    return {
        "verification": verification_updated,
        "trace": [
            TraceEvent(
                node="trust_gate",
                inputs_summary=f"trust={verification.trust_score:.2f}, ids_valid={verification.ids_valid}",
                outputs_summary=f"decision={decision}",
                latency_ms=latency,
            )
        ],
    }
