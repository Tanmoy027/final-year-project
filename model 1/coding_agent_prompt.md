# Prompt for coding agent (e.g. Claude Code)

Paste everything below into your coding agent as the task description.

---

## Project

Build an Explainable Legal AI Assistant for Bangladeshi criminal law: a Retrieval-Augmented
Generation (RAG) system with a multi-agent pipeline (Query Classifier → Retrieval → Legal
Reasoning), hybrid BM25 + dense retrieval, and short/long-term conversational memory. Every
answer must be grounded in retrieved statutory text and cite the exact act/section it came from.

## Dataset (already built — do not scrape or regenerate)

The corpus is a set of JSON files, one per act, at `./data/*.json`. Each record is one section of
an act, with this schema (fields may be `null` where not applicable to that act's structure):

```json
{
  "law_name_en": "string", "law_name_bn": "string",
  "part_no_en": "string|null", "part_no_bn": "string|null",
  "part_name_en": "string|null", "part_name_bn": "string|null",
  "chapter_no_en": "string|null", "chapter_no_bn": "string|null",
  "chapter_name_en": "string|null", "chapter_name_bn": "string|null",
  "section_no_en": "string", "section_no_bn": "string",
  "section_name_en": "string", "section_name_bn": "string",
  "content_en": "string", "content_bn": "string",
  "source_language": "en|bn"
}
```

Acts covered: the Constitution of Bangladesh, the Penal Code 1860, and the CrPC 1898.

## Bilingual retrieval design (decided — implement exactly this)

- Index `content_en` and `content_bn` as **two separate documents per section**, sharing a common
  `section_id` and full citation metadata (law name, part, chapter, section — both languages).
- Detect the query's language first (reuse simple Bangla-Unicode-range detection, or a lightweight
  langid library).
- Retrieve primarily from the document set matching the query's language, but keep the
  cross-language match available as a fallback if same-language retrieval score is low
  (handles cases where the source act was scraped/generated in only one language originally,
  per `source_language`).
- The final answer is always generated in the query's language, and citations are always rendered
  using both `section_no_en`/`section_no_bn` and `law_name_en`/`law_name_bn` regardless of which
  language document was actually retrieved — the user should never see a citation in only one
  language.

## Tech stack

- Python 3.11, LangGraph for the agent pipeline and state management.
- Sparse retrieval: `rank_bm25` (BM25Okapi), one index per language.
- Dense retrieval: `faiss-cpu` + `sentence-transformers` with a **multilingual** embedding model —
  use `intfloat/multilingual-e5-large` (or LaBSE as a fallback if that's too slow locally). Do NOT
  use an English-only embedding model; Bangla quality will silently degrade.
- Fusion: reciprocal rank fusion (RRF) to combine BM25 + FAISS results into one ranked list.
- LLM backend: Anthropic API (Claude) for the Classifier and Reasoning agents — read the API key
  from `ANTHROPIC_API_KEY` env var, never hardcode it.
- Memory: LangGraph checkpointing for short-term (within-session) state; a simple summarization
  node that periodically compresses older turns into a persisted long-term summary (JSON file or
  SQLite per session_id) for cross-session recall.

## Build phases — work through these ONE AT A TIME

After each phase: show me the code, run a small sanity-check/demo against a few real records from
the dataset, and wait for my go-ahead before starting the next phase. Do not attempt all phases in
one pass.

### Phase 1 — Corpus loading and chunking
- Load all JSON files in `./data/`, validate against the schema above, handle `null` fields
  gracefully.
- Build a `Document` structure: `{section_id, language, text, law_name, part_no, part_name,
  chapter_no, chapter_name, section_no, section_name}` — one Document per language per section.
- Sanity check: print total document count, per-act breakdown, and one full example.

### Phase 2 — Hybrid retrieval
- Build BM25 indexes (one per language) and a FAISS dense index (multilingual embeddings) over
  all Documents.
- Implement `retrieve(query: str, k: int) -> List[Document]` combining both via RRF, with the
  same-language-first / cross-language-fallback logic described above.
- Write a small benchmark script comparing BM25-only, FAISS-only, and hybrid on 5–10 hand-written
  test queries (mix of English and Bangla), reporting which sections each method retrieves.

### Phase 3 — Multi-agent pipeline (LangGraph)
- Define LangGraph state: `{query, detected_language, query_type, retrieved_docs, verified_docs,
  answer, citations, conversation_history}`.
- **Query Classifier agent**: detects language, classifies intent (e.g. definitional, procedural,
  out-of-scope), routes accordingly; reject/redirect out-of-scope questions rather than forcing
  an answer.
- **Retrieval agent**: calls the Phase 2 `retrieve()` function, filters low-relevance results.
- **Citation Verification step** (lightweight, can be a function node rather than a full LLM
  agent): checks that every citation the Reasoning agent produces actually corresponds to a
  section present in `retrieved_docs` — if not, strip or flag the unsupported citation rather than
  letting it through.
- **Legal Reasoning agent**: synthesizes a plain-language answer strictly from `verified_docs`,
  in the query's language, with explicit citations in both languages per the design above.
- Sanity check: run 3–5 real questions end-to-end and print each agent's intermediate output, not
  just the final answer — intermediate outputs must stay inspectable per the proposal's
  verifiability requirement.

### Phase 4 — Conversational memory
- Short-term: pass recent turns through LangGraph state within a session.
- Long-term: after N turns (e.g. 6), summarize older turns into a compact persisted summary keyed
  by `session_id`; load and prepend this summary on session resume.
- Sanity check: simulate a multi-turn conversation with a follow-up question that only makes sense
  given earlier context (e.g. "what about the punishment for that?") and confirm it resolves
  correctly.

### Phase 5 — Evaluation harness (build this even before fine-tuning)
- Small held-out set of test questions with expected section citations (start with ~15–20
  hand-written ones covering all three acts).
- Metrics: retrieval precision/recall@k, citation correctness (does the cited section actually
  exist and match the answer's claim), and a simple hallucination check (does the answer state
  anything not present in `verified_docs`).
- Compare hybrid+multi-agent pipeline against a no-retrieval baseline (raw LLM call, same
  question, no corpus access) on the same test set.

### Phase 6 — (stretch goal, only after Phases 1–5 are stable)
- QLoRA fine-tuning of Gemma 2 9B or TinyLlama on QA pairs derived from the corpus, as a
  swappable local-model alternative to the Claude API reasoning agent. Flag Colab/local GPU
  memory constraints before starting — confirm available hardware first.

## Repo hygiene

- `requirements.txt`, `.env.example` (no real keys), a `README.md` explaining setup and how to
  run each phase's demo/benchmark script.
- Keep phases in separate modules (`corpus.py`, `retrieval.py`, `agents.py`, `memory.py`,
  `evaluate.py`) rather than one large file.
