"""evidence_curator node — Dedupe, rerank, cap ledger (§7.3.4)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from bdlegal.schema import AgentState, Candidate, EvidenceItem, TraceEvent


def _load_records_map() -> dict[str, dict]:
    """Load records as a dict keyed by record_id."""
    records_path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "processed" / "records.jsonl"
    records = {}
    if records_path.exists():
        with open(records_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    records[rec["record_id"]] = rec
    return records


def evidence_curator(state: AgentState) -> dict[str, Any]:
    """Dedupe candidates, build the evidence ledger with eids."""
    t0 = time.time()
    candidates = state.get("candidates", [])
    max_ledger_items = 8

    if not candidates:
        return {
            "ledger": [],
            "trace": [
                TraceEvent(
                    node="evidence_curator",
                    inputs_summary="0 candidates",
                    outputs_summary="0 evidence items, insufficient",
                    latency_ms=0,
                )
            ],
        }

    # Dedupe by record_id (keep highest score)
    best: dict[str, Candidate] = {}
    for c in candidates:
        if c.record_id not in best or c.score > best[c.record_id].score:
            best[c.record_id] = c

    # Sort by score descending, cap
    sorted_candidates = sorted(best.values(), key=lambda c: c.score, reverse=True)
    top_candidates = sorted_candidates[:max_ledger_items]

    # Load full records for enrichment
    records_map = _load_records_map()

    # Build ledger
    ledger: list[EvidenceItem] = []
    for i, c in enumerate(top_candidates, 1):
        rec = records_map.get(c.record_id, {})

        # Build section labels
        law_en = rec.get("law_name_en", "")
        law_bn = rec.get("law_name_bn", "")
        sec_en = rec.get("section_no_en", "")
        sec_bn = rec.get("section_no_bn", "")
        name_en = rec.get("section_name_en", "")
        name_bn = rec.get("section_name_bn", "")

        section_label_en = f"{law_en} — s.{sec_en} {name_en}".strip()
        section_label_bn = f"{law_bn} — ধারা {sec_bn} {name_bn}".strip()

        # Determine original/translated content
        orig_lang = rec.get("orig_lang", rec.get("source_language", "bn"))
        content_orig = rec.get("content_orig", rec.get("content_bn", c.text_bn))
        content_trans = rec.get("content_trans", rec.get("content_en", c.text_en))
        translation_risk = rec.get("translation_risk", 0.0)
        act_code = rec.get("act_code", c.act_code or "PENAL")

        ev = EvidenceItem(
            eid=f"E{i}",
            record_id=c.record_id,
            act_code=act_code,
            section_label_en=section_label_en,
            section_label_bn=section_label_bn,
            text_orig=content_orig[:1000],
            text_trans=content_trans[:1000],
            orig_lang=orig_lang,
            translation_risk=translation_risk,
            retrieval_path=c.retrieval_path,
            score=c.score,
        )
        ledger.append(ev)

    latency = (time.time() - t0) * 1000
    return {
        "ledger": ledger,
        "trace": [
            TraceEvent(
                node="evidence_curator",
                inputs_summary=f"{len(candidates)} candidates, {len(best)} unique",
                outputs_summary=f"{len(ledger)} evidence items",
                latency_ms=latency,
            )
        ],
    }
