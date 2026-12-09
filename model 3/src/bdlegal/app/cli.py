"""CLI interface for BD Legal Agentic RAG (§M4, §M7).

Usage:
    python -m bdlegal.app.cli "প্রশ্ন..."
    python -m bdlegal.app.cli "What is section 302 of the Penal Code?"
    python -m bdlegal.app.cli --interactive
"""

from __future__ import annotations

import argparse
import sys
import uuid

# Ensure UTF-8 output on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

load_dotenv()

DISCLAIMER = (
    "\n[DISCLAIMER] This is legal information only, NOT legal advice. "
    "Consult a qualified lawyer for advice on your specific situation."
)


def run_query(query: str, session_id: str | None = None) -> dict:
    """Run the agentic pipeline on a single query."""
    from bdlegal.agents.graph import graph

    sid = session_id or str(uuid.uuid4())
    initial_state = {
        "session_id": sid,
        "user_query": query,
        "history": [],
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
    result = graph.invoke(initial_state)
    return result


def print_response(result: dict) -> None:
    """Pretty-print the pipeline result."""
    final = result.get("final")
    if final is None:
        print("[!] No response generated.")
        return

    # Answer
    print("\n" + "=" * 60)
    print("[ANSWER]")
    print("=" * 60)
    ans = final.answer_text if hasattr(final, "answer_text") else final.get("answer_text", "")
    print(ans)

    # Citations
    citations = final.citations if hasattr(final, "citations") else final.get("citations", [])
    if citations:
        print("\n" + "-" * 40)
        print("[CITATIONS]")
        print("-" * 40)
        for c in citations:
            eid = c.get("eid", "?")
            law = c.get("law", "")
            law_bn = c.get("law_bn", "")
            risk = c.get("translation_risk", 0)
            snippet = c.get("text_snippet", "")[:100]
            risk_marker = " [translated]" if risk > 0.5 else ""
            print(f"  [{eid}] {law} / {law_bn}{risk_marker}")
            print(f"       {snippet}...")

    # Decision
    decision = final.decision if hasattr(final, "decision") else final.get("decision", "")
    print(f"\n[DECISION] {decision}")

    # Trace
    trace_id = final.trace_id if hasattr(final, "trace_id") else final.get("trace_id", "")
    if trace_id:
        print(f"[TRACE] traces/{trace_id}.json")

    print(DISCLAIMER)


def main():
    parser = argparse.ArgumentParser(
        description="BD Legal Agentic RAG — Answer questions about Bangladeshi law"
    )
    parser.add_argument("query", type=str, nargs="?", help="Question text (Bangla, English, or mixed)")
    parser.add_argument("--session-id", type=str, default=None, help="Session ID for multi-turn conversation")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive chat mode")

    args = parser.parse_args()

    if args.interactive:
        session_id = args.session_id or str(uuid.uuid4())
        print("=== BD Legal RAG — Interactive Mode ===")
        print("Type your question in Bangla or English. Type 'exit' or 'quit' to stop.\n")
        while True:
            try:
                query = input("Query > ")
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if query.strip().lower() in ("exit", "quit", "q"):
                print("Goodbye!")
                break
            if not query.strip():
                continue
            try:
                result = run_query(query, session_id=session_id)
                print_response(result)
            except Exception as e:
                print(f"[ERROR] {e}")
            print()
    else:
        if not args.query:
            print("Error: Please provide a query or run with --interactive.")
            print("Usage: python -m bdlegal.app.cli \"your question here\"")
            sys.exit(1)
        try:
            result = run_query(args.query, session_id=args.session_id)
            print_response(result)
        except Exception as e:
            print(f"[ERROR] {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()
