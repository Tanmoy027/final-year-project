"""Run the System A LangGraph pipeline and report progress node by node.

The answer is not streamed token by token: the reasoner's draft must first pass
the verifier and the trust gate, so only checked answers ever reach the user.
What is streamed is the progress of each pipeline step.
"""

from __future__ import annotations

from typing import Any, Iterator

TERMINAL_NODES = {"finalize": "answer", "abstain": "abstain", "clarify": "clarify"}


def initial_state(session_id: str, query: str, memory_state: dict[str, Any]) -> dict[str, Any]:
    state: dict[str, Any] = {
        "session_id": session_id,
        "user_query": query,
        "history": [],
        "conversation_summary": "",
        "user_memory": "",
        "past_context": "",
        "candidates": [],
        "ledger": [],
        "retrieval_iter": 0,
        "regen_iter": 0,
        "plan": None,
        "draft": None,
        "verification": None,
        "final": None,
        "trace": [],
    }
    state.update(memory_state)
    return state


def stream_graph(state: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield ``{node_name: state_update}`` after each node (replaced in tests)."""
    from bdlegal.agents.graph import graph

    yield from graph.stream(state, stream_mode="updates")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def run(state: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``("stage", ...)`` events, then one ``("result", ...)`` event."""
    final = plan = verification = None
    kind = "error"
    stages: list[dict[str, Any]] = []

    for chunk in stream_graph(state):
        if not isinstance(chunk, dict):
            continue
        for node, update in chunk.items():
            if not isinstance(update, dict):
                continue
            latency = 0.0
            trace = update.get("trace") or []
            if trace:
                latency = float(_get(trace[-1], "latency_ms", 0.0) or 0.0)
            if update.get("plan") is not None:
                plan = update["plan"]
            if update.get("verification") is not None:
                verification = update["verification"]
            if update.get("final") is not None:
                final = update["final"]
                kind = TERMINAL_NODES.get(node, "answer")
            stage = {"node": node, "latency_ms": round(latency, 1)}
            stages.append(stage)
            yield "stage", stage

    if final is None:
        yield "result", {
            "kind": "error",
            "answer_text": "Sorry, the system could not produce a response. Please try again.",
            "decision": "abstain",
            "citations": [],
            "stages": stages,
        }
        return

    yield "result", {
        "kind": kind,
        "answer_text": _get(final, "answer_text", ""),
        "decision": _get(final, "decision", "abstain"),
        "citations": _get(final, "citations", []) or [],
        "trust_score": _get(verification, "trust_score"),
        "standalone_query": _get(plan, "standalone_query"),
        "lang": _get(plan, "lang"),
        "acts": [str(a) for a in (_get(plan, "target_acts", []) or [])],
        "stages": stages,
    }
