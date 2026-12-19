r"""Run System B (model 2/legal-ai) on the 40 questions.

    cd "model 2\legal-ai"
    python ..\..\evaluation_new_models\scripts\run_system_b.py

The project code is only imported, never changed. System B is run with its own
models from model 2/legal-ai/.env. Retrieval is also called on its own (same
function and language detection as the pipeline) to score Recall@k and MRR.
"""
import json, os, sys, time, traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EVAL = Path(__file__).resolve().parent.parent
B = EVAL.parent / "model 2" / "legal-ai"
os.chdir(B)
sys.path.insert(0, str(B))

from orchestrator.root_agent import run_pipeline
from tools.hybrid_retriever import hybrid_retrieve
from core.language_detector import detect_language

models = {k: os.environ.get(k) for k in ("ADVOCATE_A_MODEL", "ADVOCATE_B_MODEL", "JUDGE_MODEL")}
print("models:", models)
items = [json.loads(l) for l in open(EVAL / "questions_40.jsonl", encoding="utf-8") if l.strip()]
out = EVAL / "results" / "system_b_40_raw.json"
done = json.load(open(out, encoding="utf-8")) if out.exists() else {"models": models, "results": {}}
for i, it in enumerate(items, 1):
    if it["id"] in done["results"] and done["results"][it["id"]].get("ok"):
        continue
    print(f"[{i}/{len(items)}] {it['id']} {it['difficulty']}/{it['lang']}: {it['query'][:60]}", flush=True)
    lang = detect_language(it["query"])
    retrieved = [r["node_id"] for r in hybrid_retrieve(it["query"], lang=lang, top_k=10)]
    t0 = time.time()
    try:
        r, err = run_pipeline(it["query"]), None
    except Exception as exc:
        r, err = {}, f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    rec = {"ok": err is None, "query": it["query"], "lang_detected": lang, "retrieved_ids": retrieved,
           "answer_text": r.get("answer", ""), "citations": r.get("citations", []),
           "dropped_citations": r.get("dropped_citations", []), "interpretation": r.get("interpretation"),
           "confidence": r.get("confidence"), "citation_score": r.get("citation_score"),
           "latency_sec": round(time.time() - t0, 2), "error": err}
    print(f"    -> {len(rec['citations'])} citations, {rec['latency_sec']}s", flush=True)
    done["results"][it["id"]] = rec
    json.dump(done, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", out)
