r"""Score the raw results and write report tables (results/metrics.json + results/*.csv).

    python evaluation_new_models\scripts\score.py

Metrics
- answered: System A accepted (trust gate passed). System B always answers; "answered"
  there means it cited at least one section.
- Recall@1/5/10, MRR: gold section in the retrieved list.
- gold_in_evidence: gold section among the evidence the answer was written from
  (System A ledger, max 8; System B top-8 retrieval).
- gold_cited: the answer actually cites the gold section ([E#] for A, node id for B).
- hallucinated citation rate (HCR): cited ids that are not in the evidence/corpus.
- answer language match: the answer is written in the question's language.
- judge: an independent LLM (not used by either system) compares the answer with the
  gold section text: correct / partial / wrong / refused.
"""
import csv, json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EVAL = Path(__file__).resolve().parent.parent
RES = EVAL / "results"
Q = {q["id"]: q for q in map(json.loads, open(EVAL / "questions_40.jsonl", encoding="utf-8"))}
F = {f["id"]: f for f in map(json.loads, open(EVAL / "followups_10.jsonl", encoding="utf-8"))}
judge = json.load(open(RES / "judge.json", encoding="utf-8")) if (RES / "judge.json").exists() else {}
BN = re.compile(r"[\u0980-\u09FF]")


def lang_of(text):
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)|https?://\S+", " ", text or "")
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return "none"
    return "bn" if sum(1 for c in letters if BN.match(c)) / len(letters) > 0.3 else "en"


def rank_metrics(retrieved, gold):
    gold = set(gold)
    first = next((i for i, r in enumerate(retrieved) if r in gold), None)
    return {"r1": float(first is not None and first < 1), "r5": float(first is not None and first < 5),
            "r10": float(first is not None and first < 10), "mrr": 0.0 if first is None else 1 / (first + 1)}


def a_row(r, gold, lang):
    cited = set(re.findall(r"\[(E\d+)\]", r["answer_text"]))
    led = {e["eid"]: e["record_id"] for e in r["ledger"]}
    accepted = r["decision"] == "accept"
    return {
        **rank_metrics(r["retrieved_rids"], gold),
        "answered": float(accepted),
        "gold_in_evidence": float(any(v in gold for v in led.values())),
        "gold_cited": float(accepted and any(led.get(e) in gold for e in cited)),
        "n_cited": len(cited) if accepted else 0,
        "n_bad_cited": len([e for e in cited if e not in led]) if accepted else 0,
        "lang_match": float(lang_of(r["answer_text"]) == lang) if accepted else None,
        "latency": r["latency_sec"], "trust": r.get("trust_score"), "decision": r["decision"],
    }


def b_row(r, gold, lang):
    # System B's own verifier only matches ids like "PC_302" ([A-Z]+_...), so it never
    # counts "CrPC_..." citations. Citations are therefore read from the answer's
    # [SOURCE: ...] tags as well, and checked against the 8 sections it was given.
    in_text = set(re.findall(r"\b((?:CONST|PC|CrPC|CPC|CA|BLA|ICT)_[0-9]+[A-Z]*)\b", r["answer_text"]))
    cited = set(r["citations"]) | in_text
    ledger = set(r["retrieved_ids"][:8])
    return {
        **rank_metrics(r["retrieved_ids"], gold),
        "answered": float(bool(cited)),
        "gold_in_evidence": float(any(x in gold for x in r["retrieved_ids"][:8])),
        "gold_cited": float(bool(cited & set(gold))),
        "n_cited": len(cited | set(r["dropped_citations"])),
        "n_bad_cited": len((cited - ledger) | set(r["dropped_citations"])),
        "lang_match": float(lang_of(r["answer_text"]) == lang),
        "latency": r["latency_sec"], "trust": None, "decision": f"{r.get('confidence')}",
    }


def summarise(rows):
    out = {"n": len(rows)}
    for k in ("answered", "r1", "r5", "r10", "mrr", "gold_in_evidence", "gold_cited"):
        out[k] = round(st.mean(r[k] for r in rows), 3) if rows else 0
    lm = [r["lang_match"] for r in rows if r["lang_match"] is not None]
    out["lang_match"] = round(st.mean(lm), 3) if lm else None
    nc = sum(r["n_cited"] for r in rows)
    out["hcr"] = round(sum(r["n_bad_cited"] for r in rows) / nc, 3) if nc else 0.0
    out["avg_latency_s"] = round(st.mean(r["latency"] for r in rows), 2) if rows else 0
    js = [r.get("judge") for r in rows if r.get("judge")]
    for v in ("correct", "partial", "wrong", "refused"):
        out[f"judge_{v}"] = sum(1 for j in js if j == v)
    out["judge_score"] = round(sum({"correct": 1, "partial": 0.5}.get(j, 0) for j in js) / len(js), 3) if js else None
    return out


metrics, per_q = {}, []
for sysname, fname, fn in (("System A", "system_a_40_raw.json", a_row), ("System B", "system_b_40_raw.json", b_row)):
    p = RES / fname
    if not p.exists():
        continue
    raw = json.load(open(p, encoding="utf-8"))
    key = "gold_a" if sysname == "System A" else "gold_b"
    rows = []
    for qid, q in Q.items():
        r = raw["results"].get(qid)
        if not r:
            continue
        row = {"system": sysname, "id": qid, "difficulty": q["difficulty"], "lang": q["lang"], "act": q["act"],
               **fn(r, q[key], q["lang"])}
        row["judge"] = judge.get(f"{sysname}|{qid}", {}).get("verdict")
        rows.append(row)
    per_q += rows
    m = {"models": raw.get("models"), "overall": summarise(rows)}
    for grp in ("difficulty", "lang", "act"):
        m[f"by_{grp}"] = {k: summarise([r for r in rows if r[grp] == k]) for k in sorted({r[grp] for r in rows})}
    metrics[sysname] = m

# follow-ups (System A only)
p = RES / "system_a_followups_raw.json"
if p.exists():
    raw = json.load(open(p, encoding="utf-8"))
    frows = []
    for fid, f in F.items():
        r = raw["results"].get(fid)
        if not r:
            continue
        t1, t2 = r["turn1"], r["turn2"]
        a1 = a_row(t1, f["turn1"]["gold_a"], f["turn1"]["lang"])
        a2 = a_row(t2, f["turn2"]["gold_a"], f["turn2"]["lang"])
        frows.append({"id": fid, "kind": f["kind"], "turn2_query": f["turn2"]["query"],
                      "rewritten_as": t2["standalone_query"],
                      "turn1_answered": a1["answered"], "turn1_gold_cited": a1["gold_cited"],
                      "turn2_answered": a2["answered"], "turn2_r5": a2["r5"], "turn2_gold_in_evidence": a2["gold_in_evidence"],
                      "turn2_gold_cited": a2["gold_cited"], "turn2_lang_match": a2["lang_match"],
                      "turn2_trust": t2.get("trust_score"), "turn2_latency": t2["latency_sec"],
                      "judge": judge.get(f"followup|{fid}", {}).get("verdict")})
    summ = {"n": len(frows)}
    for k in ("turn1_answered", "turn1_gold_cited", "turn2_answered", "turn2_r5", "turn2_gold_in_evidence", "turn2_gold_cited"):
        summ[k] = round(st.mean(r[k] for r in frows), 3)
    lm = [r["turn2_lang_match"] for r in frows if r["turn2_lang_match"] is not None]
    summ["turn2_lang_match"] = round(st.mean(lm), 3) if lm else None
    js = [r["judge"] for r in frows if r["judge"]]
    summ["turn2_judge"] = {v: js.count(v) for v in ("correct", "partial", "wrong", "refused")}
    metrics["System A follow-ups"] = {"overall": summ, "conversations": frows}
    with open(RES / "system_a_followups_scored.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(frows[0].keys())); w.writeheader(); w.writerows(frows)

with open(RES / "per_question_scored.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(per_q[0].keys())); w.writeheader(); w.writerows(per_q)
json.dump(metrics, open(RES / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for s, m in metrics.items():
    print(s, json.dumps(m["overall"], ensure_ascii=False))
