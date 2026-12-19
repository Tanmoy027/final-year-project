# New-model evaluation: System A and System B (December 2026)

This folder holds a new test of both systems on **40 new questions** made from the
dataset, plus a **follow-up (multi-turn) test for System A**. No project code was
changed. The runners only import the code of `model 3` and `model 2/legal-ai`.

## 1. Models used

**System A (model 3).** Changed in `model 3/.env` for this test, and still set there:

| Step | Model | Was before |
| --- | --- | --- |
| Reasoner, writes the answer ("main model") | `openai/gpt-6-luna` | `deepseek-ai/deepseek-v4.1-flash-1017` |
| Query analyst, the first step | `google/gemini-3.8-flash` | `z-ai/glm-5.3-flash` |
| Verifier, the last check before the trust gate | `deepseek/deepseek-v4.1-flash-1214` | `minimax-m3.1-flash` |

**System B (model 2).** Unchanged: `z-ai/glm-5.3-flash` (Advocate A),
`minimax-m3.1-flash` (Advocate B) and `deepseek-ai/deepseek-v4.1-flash-1017` (judge).

**Answer grader.** `qwen/qwen-3.8-27b`, which neither system uses. It compares each
answer with the text of the gold section and marks it correct, partial, wrong or refused.

## 2. Questions

- **40 questions** (`questions_40.jsonl`). The sections were drawn at random from the
  dataset with seed 2026 (`sampled_sections.txt`). The draw skipped very short,
  very long and repealed sections, and took 9 Penal Code, 9 CrPC, 7 Companies Act,
  7 Labour Act, 4 CPC and 4 ICT Act sections. Each question was then written by hand
  from its section's text.
  - **Language.** 20 English and 20 Bangla.
  - **Easy (13).** Names the Act and section. Example: "দণ্ডবিধির ৩০৪ ধারায় … শাস্তি কী?"
  - **Normal (14).** Asks about the topic in plain words, with no section number.
  - **Hard (13).** A real-life situation that must be matched to the law. Example: "A thief is in my house at night, may I kill him?"
  - All 40 can be answered from the dataset, so this set does **not** test refusing
    out-of-scope questions. The earlier 50-question LegalQA-BD benchmark covers that.
- **10 follow-up conversations** (`followups_10.jsonl`), System A only. Each has two turns,
  and the second turn depends on the first. The conversation history is passed to
  turn 2 the same way the web app passes it. The types are:
  - pronoun follow-up: "What is the punishment for it?"
  - short follow-up: "আর উৎসব ছুটি কত দিন?"
  - English → Bangla switch
  - Bangla → English switch
  - topic change, where the new question must not be mixed with the old one

## 3. Results on the 40 questions

| Metric | System A (new models) | System B |
| --- | --- | --- |
| Answered (A: passed the trust gate) | 40 / 40 | 40 / 40 |
| Gold section ranked 1st (Recall@1) | 0.775 | 0.275 |
| Gold section in top 5 (Recall@5) | **1.000** | 0.450 |
| Gold section in top 10 (Recall@10) | 1.000 | 0.575 |
| MRR | **0.869** | 0.355 |
| Gold section cited in the answer | **40 / 40** | 19 / 40 |
| Citations outside the given evidence (HCR) | 0 % | 0 % |
| Answer in the question's language | 100 % | 100 % |
| Grader: correct / partial / wrong / refused | **24 / 14 / 0 / 2** | 19 / 3 / 3 / 15 |
| Grader score (correct = 1, partial = 0.5) | **0.775** | 0.512 |
| Average time per question | 34.4 s | 54.0 s |

### By difficulty (grader score · Recall@5)

| | System A | System B |
| --- | --- | --- |
| Easy (13) | 0.846 · 1.00 | 0.385 · 0.31 |
| Normal (14) | 0.750 · 1.00 | 0.607 · 0.57 |
| Hard (13) | 0.731 · 1.00 | 0.538 · 0.46 |

### By language (grader score · Recall@5)

| | System A | System B |
| --- | --- | --- |
| English (20) | 0.775 · 1.00 | 0.725 · 0.70 |
| Bangla (20) | 0.775 · 1.00 | 0.300 · 0.20 |

The per-Act numbers are in `results/metrics.json` and every question's scores are in
`results/per_question_scored.csv`.

## 4. System A follow-up test (10 conversations)

| Metric | Result |
| --- | --- |
| Follow-up answered (trust gate passed) | 10 / 10 |
| Follow-up rewritten into a full question | 10 / 10 |
| Gold section in top 5 for the follow-up | 10 / 10 |
| Gold section cited in the follow-up answer | 10 / 10 |
| Follow-up answered in its own language (incl. both switches) | 10 / 10 |
| Grader: correct / partial / wrong / refused | 8 / 2 / 0 / 0 |
| Trust score of the follow-up answers | 0.92 – 1.00 |

Examples of how the follow-up was rewritten before searching:

- "What is the punishment for it?" (after theft) → "What is the punishment for theft under the Penal Code?"
- "আর উৎসব ছুটি কত দিন?" → "বাংলাদেশ শ্রম আইন অনুযায়ী একজন শ্রমিক বছরে কত দিনের উৎসব ছুটি পান?"
- "এর শাস্তি কী?" (after an English question on extortion) → "দণ্ডবিধির অধীনে চাঁদাবাজির (extortion) শাস্তি কী?"
- Topic change (murder → Labour Act annual leave): the new question was kept as is, with no murder context added.

The two partial answers (F07 and F10) found the right section but left out part of
it, such as the rules for child workers in F10.

## 5. What the results show

1. **System A finds the right law every time on this set.** The gold section was in the
   top 5 for all 40 questions and was cited in all 40 answers, with no invented
   citations. Bangla questions did as well as English ones.
2. **Most of System A's misses are incomplete answers, not wrong ones.** No answer was
   graded wrong. The 14 partial answers usually covered only part of a long section,
   for example one subsection or one exception. In two cases (N18, N39) the answer
   said the evidence did not show the details, although the right section was in the
   evidence. The cause is in the code: the reasoner is shown only the **first 500
   characters** of each section (`agents/reasoner.py`, lines 60–61). In CrPC s.530,
   for example, the item about section 144 comes after character 500, so the model
   never saw it. Raising this limit would likely turn many partial answers into
   correct ones. It was not changed here, as you asked.
3. **System A is slower with the new models.** It took 34.4 s per question, against
   12.96 s in the thesis run. Each question passes through three model calls plus
   possible revisions, and GPT-6 Luna takes longer to answer.
4. **System B's weak point is retrieval, especially in Bangla.** Only 4 of 20 Bangla
   questions had the gold section in the top 5. All 6 easy Bangla questions name the
   section in Bangla digits (৩০৪, ৫৯ …), and System B missed every one. System B does
   not convert Bangla digits to 0–9, while System A does. In 15 answers System B said
   the retrieved sections did not cover the question. This is honest behaviour, but it
   means no answer for those questions.
5. **Bug found in System B (not fixed, as asked).** Its citation checker
   (`agents/citation_verifier.py`) only recognises ids written in capital letters, such
   as `PC_302`. It therefore never counts CrPC citations (`CrPC_540`) as verified, and
   the dashboard's "verified sources" leave CrPC sections out. In this report, System B's
   citations are also read from the `[SOURCE: …]` tags in its answers, so it is not
   penalised for this bug.

## 6. Limits of this test

- 40 questions is a small sample, so one question moves a score by 2.5 points.
- The grader is a language model. It is consistent but not a lawyer, so treat its
  verdicts as a guide.
- All questions are answerable, so this test says nothing new about out-of-scope
  refusal.
- These scores are not directly comparable with the thesis tables, which used other
  question sets and System A's old models.

## 7. Files

| File | What it is |
| --- | --- |
| `questions_40.jsonl` | The 40 questions with difficulty, language and gold section |
| `followups_10.jsonl` | The 10 two-turn conversations for System A |
| `sampled_sections.txt` | The 40 randomly drawn sections the questions came from |
| `results/system_a_40_raw.json` | System A: answer, decision, trust score, evidence, retrieval, time |
| `results/system_b_40_raw.json` | System B: answer, citations, retrieval, time |
| `results/system_a_followups_raw.json` | Both turns of every follow-up conversation |
| `results/judge.json` | The grader's verdict and reason for every answer |
| `results/metrics.json` | All scores: overall, by difficulty, language and Act |
| `results/per_question_scored.csv`, `results/system_a_followups_scored.csv` | Per-question scores; open in Excel |
| `results/log_*.txt` | Console logs of the runs |
| `scripts/` | The scripts used: make_questions, run_system_a, run_system_b, judge, score |

## 8. How to run it again

```
cd "E:\uni project final version\model 3"
venv\Scripts\python.exe ..\evaluation_new_models\scripts\run_system_a.py questions
venv\Scripts\python.exe ..\evaluation_new_models\scripts\run_system_a.py followups

cd "E:\uni project final version\model 2\legal-ai"
python ..\..\evaluation_new_models\scripts\run_system_b.py

cd "E:\uni project final version\model 3"
venv\Scripts\python.exe ..\evaluation_new_models\scripts\judge.py
venv\Scripts\python.exe ..\evaluation_new_models\scripts\score.py
```

The runners skip questions that already have a saved result. To start fresh, delete
the matching `*_raw.json` file first.
