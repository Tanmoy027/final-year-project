r"""Run System A (model 3) on the 40 questions, or on the 10 follow-up conversations.

    cd "model 3"
    venv\Scripts\python.exe ..\evaluation_new_models\scripts\run_system_a.py questions
    venv\Scripts\python.exe ..\evaluation_new_models\scripts\run_system_a.py followups

The project code is only imported, never changed. Follow-up turns get the same
conversation memory the web app gives them (bdlegal.webapp.memory.build_history).
Results are saved after every question, so a stopped run can be resumed.
"""
import json, os, sys, time, traceback, uuid
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EVAL = Path(__file__).resolve().parent.parent
A = EVAL.parent / "model 3"
os.chdir(A)
sys.path.insert(0, str(A / "src"))

import bdlegal  # noqa: F401  (loads model 3/.env)
from bdlegal.agents.graph import graph
from bdlegal.webapp.pipeline import initial_state
from bdlegal.webapp.memory import build_history


def g(o, k, d=None):
    return d if o is None else (o.get(k, d) if isinstance(o, dict) else getattr(o, k, d))


def run_turn(query, session_id, history=None):
    state = initial_state(session_id, query, {"history": history or []})
    t0 = time.time()
    try:
        res = graph.invoke(state)
        err = None
    except Exception as exc:
        res, err = {}, f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    dt = time.time() - t0
    final, plan, ver = res.get("final"), res.get("plan"), res.get("verification")
    rids, seen = [], set()
    for c in res.get("candidates", []) or []:
        r = g(c, "record_id", "")
        if r and r not in seen:
            seen.add(r); rids.append(r)
    return {
        "query": query,
        "decision": g(final, "decision", "error" if err else "abstain"),
        "answer_text": g(final, "answer_text", "") or "",
        "standalone_query": g(plan, "standalone_query"),
        "plan_lang": g(plan, "lang"),
        "target_acts": [str(a) for a in (g(plan, "target_acts", []) or [])],
        "ledger": [{"eid": g(e, "eid"), "record_id": g(e, "record_id"), "label": g(e, "section_label_en")}
                   for e in res.get("ledger", []) or []],
        "retrieved_rids": rids[:20],
        "trust_score": g(ver, "trust_score"),
        "verifier_decision": g(ver, "decision"),
        "verifier_feedback": (g(ver, "feedback", "") or "")[:600],
        "retrieval_iter": res.get("retrieval_iter"),
        "regen_iter": res.get("regen_iter"),
        "latency_sec": round(dt, 2),
        "error": err,
    }


def main(mode):
    models = {k: os.environ.get(k) for k in ("QUERY_ANALYST_MODEL", "REASONER_MODEL", "JUDGE_MODEL")}
    print("models:", models)
    src = EVAL / ("questions_40.jsonl" if mode == "questions" else "followups_10.jsonl")
    out = EVAL / "results" / ("system_a_40_raw.json" if mode == "questions" else "system_a_followups_raw.json")
    items = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    done = json.load(open(out, encoding="utf-8")) if out.exists() else {"models": models, "results": {}}
    for i, it in enumerate(items, 1):
        if it["id"] in done["results"] and done["results"][it["id"]].get("ok"):
            continue
        sid = str(uuid.uuid4())
        if mode == "questions":
            print(f"[{i}/{len(items)}] {it['id']} {it['difficulty']}/{it['lang']}: {it['query'][:60]}", flush=True)
            r = run_turn(it["query"], sid)
            rec = {"ok": r["error"] is None, **r}
        else:
            print(f"[{i}/{len(items)}] {it['id']} ({it['kind']})", flush=True)
            t1 = run_turn(it["turn1"]["query"], sid)
            hist = build_history([{"role": "user", "content": it["turn1"]["query"]},
                                  {"role": "assistant", "content": t1["answer_text"]}])
            t2 = run_turn(it["turn2"]["query"], sid, hist)
            rec = {"ok": t1["error"] is None and t2["error"] is None, "turn1": t1, "turn2": t2}
        print(f"    -> {rec.get('decision') or rec['turn2']['decision']}  "
              f"{rec.get('latency_sec') or rec['turn2']['latency_sec']}s", flush=True)
        done["results"][it["id"]] = rec
        json.dump(done, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "questions")
