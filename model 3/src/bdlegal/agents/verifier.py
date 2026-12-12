"""verifier node — Three-layer verification (§7.3.6)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from bdlegal.schema import AgentState, TraceEvent, VerificationReport


def _extract_section_refs(text: str) -> set[str]:
    """Extract section/article numbers mentioned in text."""
    refs = set()
    # English patterns
    for m in re.finditer(r"(?:section|s\.|sec\.?)\s*(\d+[A-Za-z]?)", text, re.IGNORECASE):
        refs.add(m.group(1))
    for m in re.finditer(r"(?:article)\s*(\d+[A-Za-z]?)", text, re.IGNORECASE):
        refs.add(m.group(1))
    # Bengali patterns
    bn_digit_map = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    for m in re.finditer(r"ধারা\s+([\u09E6-\u09EF\d]+[ক-হ]?)", text):
        refs.add(m.group(1).translate(bn_digit_map))
    for m in re.finditer(r"অনুচ্ছেদ\s+([\u09E6-\u09EF\d]+)", text):
        refs.add(m.group(1).translate(bn_digit_map))
    return refs


def _extract_eid_refs(text: str) -> set[str]:
    """Extract [E1], [E2], etc. from answer text."""
    return set(re.findall(r"\[E(\d+)\]", text))


def verifier(state: AgentState) -> dict[str, Any]:
    """Verify the draft answer against the evidence ledger."""
    t0 = time.time()
    draft = state.get("draft")
    ledger = state.get("ledger", [])

    if not draft:
        return {
            "verification": VerificationReport(
                ids_valid=False,
                corpus_refs_valid=False,
                decision="abstain",
                feedback="No draft answer to verify.",
            ),
            "trace": [
                TraceEvent(
                    node="verifier",
                    inputs_summary="no draft",
                    outputs_summary="abstain",
                    latency_ms=0,
                )
            ],
        }

    # The reasoner could not reach the language model: withhold, and say why.
    outage = next((c for c in draft.caveats if c.startswith("llm_unavailable: ")), None)
    if outage and not draft.answer_text.strip():
        reason = outage[len("llm_unavailable: "):]
        return {
            "verification": VerificationReport(
                # The IDs and section checks are left as passed so the trust gate keeps
                # this reason instead of replacing it with a citation error.
                ids_valid=True,
                corpus_refs_valid=True,
                decision="abstain",
                feedback=f"No answer could be written because {reason}",
            ),
            "trace": [
                TraceEvent(
                    node="verifier",
                    inputs_summary="empty draft (model unavailable)",
                    outputs_summary="abstain",
                    latency_ms=0,
                )
            ],
        }

    answer_text = draft.answer_text
    claims = draft.claims

    # Build ledger maps
    eid_set = {ev.eid for ev in ledger}
    eid_to_record = {ev.eid: ev.record_id for ev in ledger}
    record_sections = set()
    for ev in ledger:
        # Extract section number from record_id (e.g., "PENAL:302" -> "302", "PENAL:53#2" -> "53")
        parts = ev.record_id.split(":")
        if len(parts) >= 2:
            raw_sec = parts[1]
            record_sections.add(raw_sec)
            record_sections.add(raw_sec.split("#")[0])
        record_sections.update(_extract_section_refs(ev.section_label_en))
        record_sections.update(_extract_section_refs(ev.section_label_bn))

    # ── Layer 1: Deterministic checks ──────────────────────────────────
    # Check all cited eids exist
    cited_eids = set()
    for claim in claims:
        cited_eids.update(claim.evidence_ids)
    cited_eids.update(f"E{n}" for n in _extract_eid_refs(answer_text))
    ids_valid = all(eid in eid_set for eid in cited_eids)

    # Check all section numbers in answer text are in ledger
    answer_refs = _extract_section_refs(answer_text)
    corpus_refs_valid = all(ref in record_sections for ref in answer_refs) if answer_refs else True

    # ── Layer 2: Claim entailment (LLM or heuristic) ──────────────────
    claim_labels = []
    for claim in claims:
        if not claim.evidence_ids:
            claim_labels.append("UNSUPPORTED")
            continue

        # Check if cited evidence exists
        valid_eids = [eid for eid in claim.evidence_ids if eid in eid_set]
        if not valid_eids:
            claim_labels.append("UNSUPPORTED")
            continue

        # Try LLM-based entailment check
        try:
            from bdlegal.llm.base import get_task_llm

            provider = get_task_llm("judge")
            if provider is None:
                raise RuntimeError("LLM config not found")

            # Get evidence text for cited items (both official and translation)
            cited_evidence = [ev for ev in ledger if ev.eid in valid_eids]
            evidence_parts = []
            for ev in cited_evidence:
                evidence_parts.append(f"Official ({ev.orig_lang}): {ev.text_orig[:400]}")
                if ev.text_trans:
                    evidence_parts.append(f"Translation: {ev.text_trans[:400]}")
            evidence_text = "\n".join(evidence_parts)

            prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "claim_check.md"
            prompt = ""
            if prompt_path.exists():
                prompt = prompt_path.read_text(encoding="utf-8")
            prompt = prompt.replace("{claim}", claim.text).replace("{text_orig}", evidence_text)

            response = provider.generate(prompt=prompt, temperature=0.0)
            resp_upper = response.upper().strip()
            # Try to match JSON format: {"label": "..."}
            m = re.search(r'"LABEL"\s*:\s*"([A-Z_]+)"', resp_upper)
            if m and m.group(1) in ("SUPPORTED", "PARTIAL", "CONTRADICTED", "UNSUPPORTED"):
                label = m.group(1)
            elif re.search(r"\bCONTRADICTED\b", resp_upper):
                label = "CONTRADICTED"
            elif re.search(r"\bUNSUPPORTED\b", resp_upper):
                label = "UNSUPPORTED"
            elif re.search(r"\bPARTIAL\b", resp_upper):
                label = "PARTIAL"
            elif re.search(r"\bSUPPORTED\b", resp_upper):
                label = "SUPPORTED"
            else:
                label = "PARTIAL"
            claim_labels.append(label)
        except Exception:
            # Heuristic: if evidence exists, label as PARTIAL
            claim_labels.append("PARTIAL")

    # ── Layer 3: Provenance & translation-risk audit ──────────────────
    cross_lingual = []
    translation_risks = []
    for claim in claims:
        valid_eids = [eid for eid in claim.evidence_ids if eid in eid_set]
        cited_evidence = [ev for ev in ledger if ev.eid in valid_eids]
        if cited_evidence:
            translation_risks.extend(ev.translation_risk for ev in cited_evidence)
            # Cross-lingual consistency: simplified check
            cross_lingual.append(all(ev.translation_risk < 0.5 for ev in cited_evidence))
        else:
            cross_lingual.append(False)

    mean_risk = sum(translation_risks) / len(translation_risks) if translation_risks else 0.0
    support_rate = (
        (claim_labels.count("SUPPORTED") + 0.5 * claim_labels.count("PARTIAL")) / len(claim_labels)
        if claim_labels else 0.0
    )
    contradicted_count = claim_labels.count("CONTRADICTED")

    # Compute trust score
    evidence_sufficiency = min(len(ledger) / 3, 1.0)  # heuristic
    trust_features = [
        support_rate,
        1.0 if ids_valid else 0.0,
        1.0 if corpus_refs_valid else 0.0,
        evidence_sufficiency,
        1.0 - mean_risk,
        sum(cross_lingual) / len(cross_lingual) if cross_lingual else 0.0,
    ]
    trust_score = sum(trust_features) / len(trust_features) if trust_features else 0.0

    # Decision
    if not ids_valid or not corpus_refs_valid:
        decision = "revise"
        feedback = "Invalid citations detected. Please fix citation references."
    elif contradicted_count > 0:
        decision = "revise"
        feedback = f"{contradicted_count} claim(s) contradicted by evidence. Please revise."
    elif trust_score >= 0.6:
        decision = "accept"
        feedback = ""
    elif trust_score >= 0.3:
        decision = "revise"
        feedback = f"Trust score {trust_score:.2f} is below threshold. Improve evidence support."
    else:
        decision = "abstain"
        feedback = f"Trust score {trust_score:.2f} is too low. Insufficient evidence."

    verification = VerificationReport(
        ids_valid=ids_valid,
        corpus_refs_valid=corpus_refs_valid,
        claim_labels=claim_labels,
        support_rate=support_rate,
        mean_cited_translation_risk=mean_risk,
        cross_lingual_consistent=cross_lingual,
        evidence_sufficiency=evidence_sufficiency,
        trust_score=trust_score,
        decision=decision,
        feedback=feedback,
    )

    latency = (time.time() - t0) * 1000
    return {
        "verification": verification,
        "trace": [
            TraceEvent(
                node="verifier",
                inputs_summary=f"claims={len(claims)}, ledger={len(ledger)}",
                outputs_summary=f"decision={decision}, trust={trust_score:.2f}",
                latency_ms=latency,
            )
        ],
    }
