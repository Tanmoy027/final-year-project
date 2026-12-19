r"""Grade every answer against the text of its gold section with an independent LLM.

    cd "model 3"
    venv\\Scripts\\python.exe ..\\evaluation_new_models\\scripts\\judge.py

Judge model: qwen/qwen-3.8-27b (used by neither system). Verdicts:
correct / partial / wrong / refused. Saved to results/judge.json.
"""
import json, re, sys, time
from pathlib import Path
import httpx
from dotenv import dotenv_values

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EVAL = Path(__file__).resolve().parent.parent
RES = EVAL / "results"
ROOT = EVAL.parent
env = dotenv_values(ROOT / "model 3" / ".env")
URL = env.get("TOKENS_BASE_URL", "https://tokens.bd/v1") + "/chat/completions"
MODEL = "qwen/qwen-3.8-27b"
recs = {r["record_id"]: r for r in map(json.loads, open(ROOT / "model 3/data/processed/records.jsonl", encoding="utf-8"))}

PROMPT = """You grade a legal assistant's answer about Bangladeshi law.

QUESTION:
{q}

GOLD LAW TEXT (the provision that answers the question):
{gold}

ASSISTANT ANSWER:
{a}

Grade the answer:
- "correct": it answers the question and agrees with the gold text on the key legal point (e.g. the rule, the punishment, the time limit).
- "partial": on the right topic, but misses or blurs a key point, or is only partly consistent with the gold text.
- "wrong": contradicts the gold text, or answers with the wrong law.
- "refused": it declines, withholds the answer, or says the evidence is not enough.
The answer may be in Bangla or English; judge the meaning. Reply with JSON only:
{{"verdict": "correct|partial|wrong|refused", "reason": "<one short sentence>"}}"""


def gold_text(ids):
    return "\n\n".join(f"{recs[i]['law_name_en']} s.{recs[i]['section_no_en']} {recs[i]['section_name_en']}:\n"
                       f"{recs[i]['content_en'][:2500]}" for i in ids)


def ask(q, gold, a):
    body = {"model": MODEL, "max_tokens": 2048, "temperature": 0,
            "messages": [{"role": "user", "content": PROMPT.format(q=q, gold=gold, a=(a or "(empty)")[:4000])}]}
    for attempt in range(3):
        try:
            r = httpx.post(URL, headers={"Authorization": "Bearer " + env["TOKENS_API_KEY"]}, json=body, timeout=120)
            txt = r.json()["choices"][0]["message"]["content"] or ""
            m = re.search(r"\{.*\}", txt, re.S)
            j = json.loads(m.group(0))
            if j.get("verdict") in ("correct", "partial", "wrong", "refused"):
                return j
        except Exception as exc:
            print("   retry:", exc)
            time.sleep(3)
    return {"verdict": None, "reason": "judge failed"}


out = RES / "judge.json"
done = json.load(open(out, encoding="utf-8")) if out.exists() else {}
Q = {q["id"]: q for q in map(json.loads, open(EVAL / "questions_40.jsonl", encoding="utf-8"))}
jobs = []
for sysname, fname in (("System A", "system_a_40_raw.json"), ("System B", "system_b_40_raw.json")):
    p = RES / fname
    if p.exists():
        for qid, r in json.load(open(p, encoding="utf-8"))["results"].items():
            jobs.append((f"{sysname}|{qid}", Q[qid]["query"], Q[qid]["gold_a"], r["answer_text"]))
p = RES / "system_a_followups_raw.json"
if p.exists():
    F = {f["id"]: f for f in map(json.loads, open(EVAL / "followups_10.jsonl", encoding="utf-8"))}
    for fid, r in json.load(open(p, encoding="utf-8"))["results"].items():
        q = f"(Earlier question: {F[fid]['turn1']['query']})\nFollow-up: {F[fid]['turn2']['query']}"
        jobs.append((f"followup|{fid}", q, F[fid]["turn2"]["gold_a"], r["turn2"]["answer_text"]))
for key, q, gold, a in jobs:
    if done.get(key, {}).get("verdict"):
        continue
    done[key] = ask(q, gold_text(gold), a)
    print(key, done[key]["verdict"], "-", done[key].get("reason", "")[:90])
    json.dump(done, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("judged", len(done))
