"""xref_walker node — Follow cross-references to expand retrieval (§7.3.3)."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

from bdlegal.schema import AgentState, Candidate, TraceEvent


def _load_graph():
    """Load the NetworkX reference graph if available."""
    graph_path = Path(__file__).resolve().parent.parent.parent.parent / "indexes" / "graph.pkl"
    if graph_path.exists():
        with open(graph_path, "rb") as f:
            return pickle.load(f)
    return None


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


def xref_walker(state: AgentState) -> dict[str, Any]:
    """Expand candidate set by following cross-reference edges."""
    t0 = time.time()
    candidates = state.get("candidates", [])
    plan = state.get("plan")

    if not candidates:
        return {
            "candidates": [],
            "trace": [
                TraceEvent(
                    node="xref_walker",
                    inputs_summary="0 candidates",
                    outputs_summary="0 expanded",
                    latency_ms=0,
                )
            ],
        }

    # Sort candidates by score, take top seed_k
    seed_k = 5
    max_depth = 2
    max_added = 8

    sorted_candidates = sorted(candidates, key=lambda c: c.score, reverse=True)
    seeds = sorted_candidates[:seed_k]
    existing_ids = {c.record_id for c in candidates}

    # Try graph-based expansion
    graph = _load_graph()
    records_map = _load_records_map()
    expanded: list[Candidate] = []

    min_seed_score = min((c.score for c in seeds), default=0.01)

    if graph is not None:
        visited = set()
        queue = [(c.record_id, 0, c.record_id) for c in seeds]

        while queue and len(expanded) < max_added:
            current_id, depth, source_id = queue.pop(0)
            if current_id in visited or depth > max_depth:
                continue
            visited.add(current_id)

            if current_id not in existing_ids and current_id in records_map:
                rec = records_map[current_id]
                expanded.append(
                    Candidate(
                        record_id=current_id,
                        chunk_idx=0,
                        act_code=rec.get("act_code", ""),
                        text_en=rec.get("content_en", "")[:500],
                        text_bn=rec.get("content_bn", "")[:500],
                        score=min_seed_score * 0.7,
                        retrieval_path=[f"xref:{source_id}"],
                    )
                )
                existing_ids.add(current_id)

            # Follow edges
            if graph.has_node(current_id):
                for neighbor in graph.neighbors(current_id):
                    edge_data = graph.get_edge_data(current_id, neighbor, default={})
                    if edge_data.get("edge_type") == "REFERS_TO":
                        queue.append((neighbor, depth + 1, current_id))

    # Attach definitions sections for touched acts
    touched_acts = set()
    for c in list(candidates) + expanded:
        if hasattr(c, "act_code") and c.act_code:
            touched_acts.add(c.act_code)

    for act_code in touched_acts:
        for rid, rec in records_map.items():
            if (
                rec.get("act_code") == act_code
                and rec.get("is_definitions")
                and rid not in existing_ids
                and len(expanded) < max_added
            ):
                expanded.append(
                    Candidate(
                        record_id=rid,
                        chunk_idx=0,
                        act_code=act_code,
                        text_en=rec.get("content_en", "")[:500],
                        text_bn=rec.get("content_bn", "")[:500],
                        score=min_seed_score * 0.5,
                        retrieval_path=["definitions"],
                    )
                )
                existing_ids.add(rid)

    latency = (time.time() - t0) * 1000
    return {
        "candidates": expanded,
        "trace": [
            TraceEvent(
                node="xref_walker",
                inputs_summary=f"seeds={len(seeds)}, candidates={len(candidates)}",
                outputs_summary=f"{len(expanded)} expanded nodes",
                latency_ms=latency,
            )
        ],
    }
