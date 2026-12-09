"""act_retriever node — Run hybrid retrieval per act (§7.3.2)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from bdlegal.schema import AgentState, Candidate, TraceEvent

_hybrid_retriever = None


def _get_hybrid_retriever():
    global _hybrid_retriever
    if _hybrid_retriever is None:
        from bdlegal.retrieval.hybrid import HybridRetriever
        _hybrid_retriever = HybridRetriever()
    return _hybrid_retriever


def _load_records() -> list[dict]:
    """Load processed records from records.jsonl."""
    records_path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "processed" / "records.jsonl"
    if not records_path.exists():
        return []
    records = []
    with open(records_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def _simple_search(query: str, records: list[dict], act_codes: list[str], top_k: int = 10) -> list[Candidate]:
    """Simple keyword-based search fallback when indexes aren't built yet."""
    query_lower = query.lower()
    query_terms = set(query_lower.split())

    scored = []
    for rec in records:
        if rec.get("act_code") not in act_codes:
            continue

        # Score based on term overlap in both languages
        text_en = (rec.get("content_en", "") + " " + rec.get("section_name_en", "")).lower()
        text_bn = rec.get("content_bn", "") + " " + rec.get("section_name_bn", "")
        combined = text_en + " " + text_bn

        score = sum(1 for term in query_terms if term in combined)
        # Boost definitions sections
        if rec.get("is_definitions"):
            score += 0.5

        if score > 0:
            scored.append((rec, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    candidates = []
    for rec, score in scored[:top_k]:
        candidates.append(
            Candidate(
                record_id=rec["record_id"],
                chunk_idx=0,
                act_code=rec.get("act_code", ""),
                text_en=rec.get("content_en", "")[:500],
                text_bn=rec.get("content_bn", "")[:500],
                score=score,
                retrieval_path=[f"hybrid:{rec.get('act_code', '')}"],
            )
        )
    return candidates


def act_retriever(state: AgentState) -> dict[str, Any]:
    """Retrieve relevant sections for each target act."""
    t0 = time.time()
    plan = state.get("plan")
    if not plan:
        return {
            "candidates": [],
            "trace": [
                TraceEvent(
                    node="act_retriever",
                    inputs_summary="no plan",
                    outputs_summary="0 candidates",
                    latency_ms=0,
                )
            ],
        }

    target_acts = plan.target_acts if hasattr(plan, "target_acts") else []
    sub_questions = plan.sub_questions if hasattr(plan, "sub_questions") else [plan.standalone_query]
    query = plan.standalone_query if hasattr(plan, "standalone_query") else state.get("user_query", "")

    queries_to_search = list(dict.fromkeys([query] + sub_questions))

    records = _load_records()
    records_by_id = {r["record_id"]: r for r in records}

    # Extract direct section references from query (e.g. section 302, ধারা ৩০২)
    import re
    direct_secs = set()
    for m in re.finditer(r"(?:section|s\.|sec\.?)\s*(\d+[A-Za-z]?)", query, re.IGNORECASE):
        direct_secs.add(m.group(1))
    for m in re.finditer(r"(?:article)\s*(\d+[A-Za-z]?)", query, re.IGNORECASE):
        direct_secs.add(m.group(1))
    bn_map = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    for m in re.finditer(r"ধারা\s+([\u09E6-\u09EF\d]+[ক-হ]?)", query):
        direct_secs.add(m.group(1).translate(bn_map))
    for m in re.finditer(r"অনুচ্ছেদ\s+([\u09E6-\u09EF\d]+)", query):
        direct_secs.add(m.group(1).translate(bn_map))

    all_candidates: list[Candidate] = []

    # Inject direct section matches with high score
    for act_code in target_acts:
        for sec in direct_secs:
            for suffix in ["", "#2", "#3"]:
                candidate_id = f"{act_code}:{sec}{suffix}"
                if candidate_id in records_by_id:
                    rec = records_by_id[candidate_id]
                    all_candidates.append(
                        Candidate(
                            record_id=candidate_id,
                            chunk_idx=0,
                            act_code=act_code,
                            text_en=rec.get("content_en", "")[:500],
                            text_bn=rec.get("content_bn", "")[:500],
                            score=0.1,  # higher than RRF scores (~0.016)
                            retrieval_path=[f"direct:{act_code}:{sec}"],
                        )
                    )

    # Try to use the full retrieval pipeline
    try:
        hybrid = _get_hybrid_retriever()

        for act_code in target_acts:
            for sq in queries_to_search:
                results = hybrid.search(sq, top_k=10, act_codes=[act_code])
                for item in results:
                    chunk = item.get("chunk", {})
                    all_candidates.append(
                        Candidate(
                            record_id=chunk.get("record_id", ""),
                            chunk_idx=chunk.get("chunk_idx", 0),
                            act_code=act_code,
                            text_en=chunk.get("text_en", ""),
                            text_bn=chunk.get("text_bn", ""),
                            score=item.get("score", 0),
                            retrieval_path=[f"hybrid:{act_code}"],
                        )
                    )
    except Exception:
        # Fallback to simple search
        for act_code in target_acts:
            for sq in sub_questions:
                candidates = _simple_search(sq, records, [act_code], top_k=10)
                all_candidates.extend(candidates)

    latency = (time.time() - t0) * 1000
    return {
        "candidates": all_candidates,
        "trace": [
            TraceEvent(
                node="act_retriever",
                inputs_summary=f"acts={target_acts}, questions={len(sub_questions)}",
                outputs_summary=f"{len(all_candidates)} candidates",
                latency_ms=latency,
            )
        ],
    }
