# PROJECT_SPEC.md — Provenance-Aware Cross-Act Agentic RAG for Bangladeshi Law

> **For the coding agent:** Read this whole file before writing code. Build milestone by milestone (§9).
> After each milestone: run tests, summarize what you did, list any deviations, then **stop and report**
> if any acceptance criterion fails. Never skip ahead.
>
> **Suggested first prompt:** "Follow PROJECT_SPEC.md. Do M0 and M1 only. Inspect `data/raw/all_laws.json`,
> produce the data report described in M1, and stop."

---

## 1. Ground rules (non-negotiable)

1. **Never invent legal text.** Every statutory string shown to a user must come verbatim from `all_laws.json`.
2. **No secrets in code.** API keys come from environment variables (`.env`, git-ignored).
3. **Determinism.** Fix random seeds; LLM calls at temperature 0 unless stated; cache every LLM call (SQLite, keyed by hash of model+prompt+params).
4. **Typed and validated.** Use Pydantic models for all data crossing module boundaries. LLM outputs must be parsed against a schema; on parse failure retry once, then fail loudly.
5. **Prompts live in files** under `src/bdlegal/prompts/`, not inline strings.
6. **Trace everything.** Each agent node appends a `TraceEvent` (node, inputs summary, outputs summary, latency, tokens) to state. Save one JSON trace per query.
7. **Do not guess data facts.** Inspect the actual data first (distinct `law_name_en`, `_source_file`, `source_language` counts, null patterns) and write findings into the data report before coding against assumptions.
8. **Scope:** statutory text only (7 acts). No case law. No fine-tuning in the MVP. No long-term user memory in the MVP.
9. **Legal-information disclaimer** must appear in every user-facing output: informational only, not legal advice.
10. If a spec item is ambiguous or contradicts the data, **ask the human** (write the question in `QUESTIONS.md`) rather than silently choosing.

---

## 2. Project summary

**Goal.** Answer Bangla, English, and mixed-language questions about seven Bangladeshi acts with
citations that can be traced to exact sections, refusing to answer when evidence is insufficient.

**Three combined contributions**

| # | Component | What it adds |
|---|-----------|--------------|
| 1 | Provenance-aware bilingual layer | Uses `source_language` to anchor citations to *official* text; per-record translation-risk score; retrieval-side ablation |
| 2 | Cross-act router + reference graph | Routes to relevant acts, retrieves in parallel, follows cross-references and attaches definition sections |
| 3 | Verifier + calibrated abstention | Deterministic citation checks, claim-level entailment, translation-risk audit, trust gate with calibrated threshold |

**Positioning (keep in mind for the paper).** Closest prior work: LabourCrew (arXiv:2609.27814; single act, Bangla; graph + evidence ledger + conformal trust gate),
Mina (arXiv:2511.08605; bilingual agent, Bar exam eval), LegalRAG (arXiv:2504.16121), L-MARS (arXiv:2509.00761),
MAP-Law (arXiv:2605.01486), LegalMALR (arXiv:2601.17692). Our differences: **multi-act + cross-act reasoning, bilingual queries,
and translation-provenance-aware verification.** Hybrid BM25+dense retrieval is a *baseline*, not a contribution.

**Hypotheses (drive the ablations in §8)**

- **H1** Retrieving over both language sides beats original-only and translated-only, especially for Bangla queries.
- **H2** Router + graph walker improves recall on cross-act questions vs. flat hybrid retrieval.
- **H3** The verifier reduces hallucinated/unsupported citations vs. an agentic pipeline without it.
- **H4** A calibrated trust gate keeps the false-accept rate at or below target α (e.g., 0.10) on held-out data.
- **H5** Translation-risk score correlates with human-judged translation quality (Spearman ρ reported).

---

## 3. Dataset contract

File: `data/raw/all_laws.json` — JSON array, 2,389 objects, UTF-8, one object per section/article, 18 fields.

| Field(s) | Meaning |
|---|---|
| `law_name_en`, `law_name_bn` | Act title |
| `part_no_en/bn`, `part_name_en/bn` | Part number/name; **null** if act has no Parts |
| `chapter_no_en/bn`, `chapter_name_en/bn` | Chapter number/name; **null** if act has no Chapters |
| `section_no_en/bn` | Section or constitutional Article number (English = Arabic digits, Bangla = Bengali digits) |
| `section_name_en/bn` | Heading |
| `content_en/bn` | Full text |
| `source_language` | `"en"` or `"bn"` = language of the **official original**; the other side is **machine-translated** |
| `_source_file` | Act-specific provenance file |

**Semantics to respect**

- `null` in Part/Chapter fields = *structurally not applicable*, NOT a missing value. Never fill with placeholders.
- A missing `section_no_bn` or `content_bn`/`content_en` **is** a genuine gap (the dataset paper notes a handful, flagged for retranslation). Detect and report them; exclude from indexing only if both sides are unusable.
- Expected counts: Constitution 166, CPC 169, CrPC 594, Companies 418, ICT 90, Labour 369, Penal Code 583.

**Known limitations to check and document (do not assume):**

- Whether Schedules (e.g., CrPC First Schedule classifying offences) are present. If absent, record it in the data report and in the limitations section of the paper.
- No amendment/temporal versioning; the corpus is a single snapshot.
- Alphanumeric section numbers (e.g., `144A`) and possible duplicate/omitted/repealed sections — handle in `record_id` construction.

**Derived fields (computed in M1, written to `data/processed/records.jsonl`)**

```python
record_id: str            # f"{ACT_CODE}:{section_no_en}", suffix "#2","#3" on collision
act_code: str             # CONST | CPC | CRPC | COMPANIES | ICT | LABOUR | PENAL  (mapping from data, in configs/acts.yaml)
orig_lang: str            # = source_language
content_orig, content_trans, heading_orig, heading_trans: str
is_definitions: bool      # heading matches interpretation/definitions (en) or সংজ্ঞা/ব্যাখ্যা (bn); verify manually per act
has_gap: bool             # a required field is missing
translation_risk: float   # 0..1, see §5.3
```

---

## 4. Repository layout

```
bd-legal-agentic-rag/
├── PROJECT_SPEC.md
├── QUESTIONS.md                      # agent writes open questions for the human here
├── README.md
├── pyproject.toml
├── Makefile
├── .env.example
├── configs/
│   ├── default.yaml
│   └── acts.yaml                     # law_name -> ACT_CODE mapping, definitions-section patterns
├── data/
│   ├── raw/all_laws.json
│   ├── glossary/legal_terms.csv      # HUMAN provides (locked translation glossary), optional
│   ├── processed/                    # records.jsonl, chunks.jsonl, edges.jsonl, translation_risk.jsonl
│   └── eval/                         # questions.dev.jsonl, questions.test.jsonl, human_labels/
├── indexes/                          # bm25/, faiss/ (git-ignored)
├── reports/                          # data_report.md, eval tables, figures
├── src/bdlegal/
│   ├── schema.py                     # Pydantic models
│   ├── data/{load.py, chunk.py, refs.py, translation_risk.py, report.py}
│   ├── retrieval/{tokenize_bn.py, bm25.py, dense.py, hybrid.py, rerank.py}
│   ├── graph/{build.py, walk.py}
│   ├── llm/{base.py, gemini.py, ollama.py, cache.py}
│   ├── prompts/{query_analyst.md, reasoner.md, claim_check.md, rewrite.md}
│   ├── agents/{state.py, query_analyst.py, retrieve.py, walker.py, curator.py,
│   │           reasoner.py, verifier.py, gate.py, graph.py}
│   ├── eval/{build_questions.py, metrics.py, run_baselines.py, judge.py, calibrate.py}
│   └── app/{cli.py, api.py}
└── tests/
```

**Stack:** Python 3.11+, Pydantic v2, LangGraph, `rank_bm25` (or Pyserini/tantivy if preferred), FAISS (`faiss-cpu`),
`sentence-transformers`, NetworkX, FastAPI, pytest, ruff. Pin versions in `pyproject.toml`; verify LangGraph API against the installed version.

---

## 5. Data layer (M1, M3)

### 5.1 Load, validate, normalize
- Load with a Pydantic `RawRecord` model (all 18 fields; Part/Chapter optional).
- Normalize Unicode (NFC). Convert Bengali digits to ASCII **only in derived/index fields**, never overwrite raw text.
- Build `records.jsonl`. Produce `reports/data_report.md`: counts per act, `source_language` distribution per act, null patterns per field per act, gap list, duplicate section numbers, length statistics (chars/tokens) per act, presence/absence of Schedules.

### 5.2 Chunking
- Unit = one section. If it exceeds `max_chunk_tokens` (default 512 for the embedder), split at sub-section markers `(1)`, `(2)`, `(a)`… keeping **provisos, explanations, exceptions, illustrations** attached to the parent clause they modify.
- Every chunk stores `record_id`, `chunk_idx`, and a **contextual header**: `"{law_name} › {part_name} › {chapter_name} › s.{section_no} {section_name}"` in both languages. Prepend the header to text before embedding/BM25.
- Evidence and citations are aggregated to **record (section) level**.

### 5.3 Translation-risk score (contribution 1)
Compute per record, write to `translation_risk.jsonl`:

| Signal | How |
|---|---|
| `xling_sim` | cosine similarity of multilingual embeddings of `content_bn` vs `content_en` (low = suspicious) |
| `num_mismatch` | normalized digits and section references appearing in one side but not the other |
| `len_outlier` | z-score of char-length ratio vs. act-level median ratio |
| `glossary_violation` | if `data/glossary/legal_terms.csv` exists: glossary source term present but its locked target term absent |

`translation_risk = clip(w1*(1-xling_sim_norm) + w2*num_mismatch + w3*len_outlier_norm + w4*glossary_violation, 0, 1)`; weights in config.

**Validation (H5):** sample 100 records stratified by act and risk decile → human rates translation quality (0 good / 1 minor / 2 major error). Report Spearman ρ between score and rating. Provide a CSV template in `data/eval/human_labels/translation_quality_template.csv`.

### 5.4 Cross-reference extraction and graph (contribution 2, M3)
**Nodes:** `Act`, `Part`, `Chapter`, `Section` (from hierarchy fields; skip null levels).
**Edges (typed, with `method` and `confidence`):**

- `CONTAINS` (Act→Part→Chapter→Section) — from fields, confidence 1.0
- `NEXT` (Section→next Section in same act, by order in file)
- `REFERS_TO` (Section→Section, possibly cross-act) — extracted from text
- `DEFINES_FOR` (definitions section → every section in same act) — used only by the walker's "attach definitions" step, not stored densely (compute on demand)

**Reference extraction pipeline**
1. **Regex pass** on both language sides. Starting patterns (validate against real text, extend as needed):
   - EN: `section(s)? \d+[A-Z]?( (and|to|,) \d+[A-Z]?)*`, `Article \d+`, `sub-section \(\d+\)`, and act mentions like `of the Penal Code`, `of the Code`, `of this Act`.
   - BN: `ধারা <bengali-digits>`, `অনুচ্ছেদ <bengali-digits>`, `উপধারা`, and act-name mentions.
2. **Resolve target act:** default = same act; if an act name is mentioned nearby, resolve via `configs/acts.yaml` aliases. Unresolved → drop or mark `confidence < 0.5`.
3. **Resolve target section:** must exist in `records.jsonl`; otherwise discard and log to `reports/unresolved_refs.csv`.
4. **LLM pass (only for ambiguous cases):** given the sentence and candidate targets, return the target `record_id` or `NONE`. Cache results.
5. Write `edges.jsonl` and a NetworkX graph (`indexes/graph.pkl`).

**Audit requirement:** manually check a random sample of 100 `REFERS_TO` edges; report precision in `reports/edge_audit.md` (template with columns: edge, sentence, correct Y/N).

---

## 6. Retrieval layer (M2)

**Indexes (per chunk, both language sides):**

- BM25 over Bangla side; BM25 over English side.
- Dense (FAISS, inner product on normalized vectors): one vector per side per chunk.
- Each side carries `side_is_original: bool` (true if that side equals the record's `source_language`). This flag powers the H1 ablation via `retrieval_side ∈ {orig, trans, both}`.

**Embedding model:** configurable; default `BAAI/bge-m3` (multilingual, handles Bangla). Also test `intfloat/multilingual-e5-large` as an alternative in M2 and keep the better one on the dev pilot set.

**Bangla BM25 tokenizer (`tokenize_bn.py`):** NFC normalize; map Bengali digits to ASCII; strip punctuation; whitespace split. Provide an optional char n-gram (3–5) variant; choose by dev recall. Keep a tokenizer interface so alternatives can be swapped.

**Fusion:** Reciprocal Rank Fusion across the four rankers (bn-BM25, en-BM25, bn-dense, en-dense), then collapse chunks → records (max score).
**Rerank:** multilingual cross-encoder (default `BAAI/bge-reranker-v2-m3`) on top-50 → top-10.
**Filters:** optional `act_codes` filter (used by act-specialist retrievers).
**Query handling:** detect language (bn / en / mixed). Produce a translated query variant in the other language (LLM, with glossary if available); run BM25 with each language's query on its own index; dense uses original + translated query.

**Baselines to implement here (all share the same index):**

| ID | System |
|----|--------|
| B0 | LLM only, no retrieval |
| B1 | BM25 only |
| B2 | Dense only |
| B3 | Hybrid (RRF), single-call generation |
| B4 | Hybrid + rerank, single-call generation |
| B5 | Hierarchical/graph-lite RAG (retrieve section + its chapter heading + parent context), single-call |
| B6 | Full agentic pipeline **without** verifier/gate (built in M4) |

---

## 7. Agent layer (M4–M5)

### 7.1 Schemas (in `schema.py`)

```python
class QueryPlan(BaseModel):
    lang: Literal["bn", "en", "mixed"]
    standalone_query: str                 # follow-ups resolved using history
    sub_questions: list[str]              # decomposition, max 4
    target_acts: list[ActCode]            # router output, multi-label
    needs_clarification: bool
    clarification_question: str | None
    out_of_scope: bool                    # case law, uncovered acts, non-legal
    out_of_scope_reason: str | None

class EvidenceItem(BaseModel):
    eid: str                              # "E1", "E2", ...
    record_id: str
    act_code: ActCode
    section_label_en: str; section_label_bn: str
    text_orig: str; text_trans: str
    orig_lang: Literal["en", "bn"]
    translation_risk: float
    retrieval_path: list[str]             # e.g. ["hybrid:PENAL", "xref:CRPC:154"]
    score: float

class Claim(BaseModel):
    text: str
    evidence_ids: list[str]               # must be subset of ledger eids

class DraftAnswer(BaseModel):
    answer_text: str                      # in user's language, with [E#] markers
    claims: list[Claim]
    caveats: list[str]

class VerificationReport(BaseModel):
    ids_valid: bool                       # deterministic: all cited eids exist
    corpus_refs_valid: bool               # deterministic: every section number in answer text is in ledger
    claim_labels: list[Literal["SUPPORTED","PARTIAL","UNSUPPORTED","CONTRADICTED"]]
    support_rate: float
    mean_cited_translation_risk: float
    cross_lingual_consistent: list[bool]  # claim also supported by translated side / vice versa
    evidence_sufficiency: float           # from curator
    trust_score: float
    decision: Literal["accept","revise","abstain"]
    feedback: str                         # passed to reasoner on "revise"
```

### 7.2 State and graph (LangGraph)

```python
class AgentState(TypedDict):
    session_id: str
    history: list[Message]                         # short-term memory (checkpointer)
    user_query: str
    plan: QueryPlan | None
    candidates: Annotated[list[Candidate], operator.add]   # merged from parallel retrievers
    ledger: list[EvidenceItem]
    retrieval_iter: int                            # max 2 rewrites
    draft: DraftAnswer | None
    verification: VerificationReport | None
    regen_iter: int                                # max 2 regenerations
    final: FinalResponse | None
    trace: Annotated[list[TraceEvent], operator.add]
```

**Nodes and edges**

```
START → query_analyst
  ├─ needs_clarification → clarify → END
  ├─ out_of_scope        → abstain → END
  └─ else → fan-out (Send) one `act_retriever` per act in plan.target_acts
                → join → xref_walker → evidence_curator
        evidence_curator:
          ├─ sufficient → reasoner
          ├─ insufficient & retrieval_iter < 2 → rewrite_query → fan-out (loop)
          └─ insufficient & retrieval_iter ≥ 2 → abstain
  reasoner → verifier → trust_gate
        trust_gate:
          ├─ accept → finalize → END
          ├─ revise & regen_iter < 2 → reasoner (with verifier.feedback)
          └─ else → abstain → END
```

### 7.3 Node specifications

1. **`query_analyst`** — LLM, structured output `QueryPlan`. Detects language; resolves follow-ups from `history`; decomposes; routes to acts (multi-label); flags ambiguity (ask *one* short clarifying question) and out-of-scope (case law, uncovered statutes, requests for personal legal advice about a specific case outcome).
2. **`act_retriever`** (parallel via `Send`) — runs §6 retrieval with `act_codes=[one act]` for each sub-question; returns top-10 candidates per act. No LLM except query translation.
3. **`xref_walker`** — seeds = top-5 merged candidates. Follow `REFERS_TO` edges (out and in) to depth ≤ 2, budget ≤ 8 added nodes. For each act touched, optionally attach that act's `is_definitions` sections if the question uses defined terms (cheap heuristic: reranker score of definitions section vs. query above threshold). Score expanded nodes with the reranker against the query; keep those above `walker_min_score`. Record path in `retrieval_path`.
4. **`evidence_curator`** — dedupe, final rerank, cap ledger at `max_ledger_items` (default 8). Assign `eid`s. Compute `evidence_sufficiency ∈ [0,1]` (LLM judge: "do these provisions together contain what is needed to answer each sub-question?" + retrieval-score features). If insufficient, emit rewrite hints.
5. **`reasoner`** — LLM. **Sees only the ledger.** Answers in the user's language, plain-language explanation, every factual claim carries `[E#]`. Must quote or paraphrase from `text_orig` (official text); may consult `text_trans` for comprehension only. Must state when the ledger does not cover a sub-question. Output `DraftAnswer`. On revision, receives `verification.feedback`.
6. **`verifier`** — three layers:
   - **Deterministic:** `ids_valid`; `corpus_refs_valid` (regex all section/article numbers mentioned in the answer text, normalize digits, require each to appear in the ledger); flag any citation to a `record_id` not in the corpus.
   - **Claim entailment:** for each claim, LLM (`claim_check.md`) labels SUPPORTED / PARTIAL / UNSUPPORTED / CONTRADICTED against its cited `text_orig`. Use a different model family from the reasoner where possible.
   - **Provenance & translation-risk audit (contribution 1):** for each claim, (a) record whether support exists in `text_orig`; (b) run the same check against `text_trans` — `cross_lingual_consistent` is true if both agree; (c) collect `translation_risk` of cited records. Claims supported only via translated text are downgraded.
7. **`trust_gate`** — combine features into `trust_score` (see §7.4); decide accept / revise / abstain.
8. **`finalize`** — render answer with citations in the user's language: `"{law_name_x} — s.{section_no_x}"`, show official-text snippets, mark any statement relying on machine-translated text, append disclaimer, save trace.
9. **`clarify` / `abstain`** — abstain messages must say *why* (out of scope / insufficient evidence / failed verification) and suggest consulting a lawyer or the official portal.

**Short-term memory:** LangGraph checkpointer keyed by `session_id`; `history` truncated to last N turns (config). **Long-term memory is out of MVP** (privacy risk and error propagation). Stretch goal: opt-in topic-only summaries, never personal case facts.

### 7.4 Trust score and calibration

Features: `support_rate`, `ids_valid`, `corpus_refs_valid`, `evidence_sufficiency`, `mean_cited_translation_risk`, fraction of cross-lingually-consistent claims, `contradicted_count`.

1. Train a small interpretable model (logistic regression) on the **dev** set to predict "answer is correct AND faithful" (label from §8 judging + human check) → `trust_score ∈ [0,1]`.
2. Choose threshold τ on dev by grid search so that empirical false-accept rate ≤ α (default 0.10); plot risk–coverage curve.
3. **Upgrade (M5 stretch):** select τ with a distribution-free procedure (conformal risk control / Learn-then-Test style) and report the guarantee's assumptions and dev-set size honestly.
4. Report on **test**: false-accept rate, coverage (fraction answered), abstention correctness on unanswerable questions.

Hard rules regardless of score: `ids_valid == False` or `corpus_refs_valid == False` → never accept; any `CONTRADICTED` claim → revise or abstain.

### 7.5 Prompt skeletons (store as files; refine during dev)

**`query_analyst.md`**
```
You route legal questions about Bangladeshi statutes. Covered acts: {act_list_with_codes}.
Not covered: case law, other statutes, advice on the outcome of a specific case.
Given the conversation history and the latest user message, return JSON matching QueryPlan.
- Resolve pronouns/follow-ups into standalone_query, in the user's language.
- target_acts: every act plausibly needed (multi-label); empty only if out_of_scope.
- Set needs_clarification only if a critical fact changes which law applies; ask ONE short question.
Return JSON only.
```

**`reasoner.md`**
```
You explain Bangladeshi law using ONLY the evidence provided. Answer in {user_lang}.
Rules:
1. Every factual statement must end with its evidence marker(s), e.g. [E2].
2. Base statements on the OFFICIAL text (text_orig). The other side is machine-translated; use it only to aid comprehension.
3. Do not mention any section or article number that is not in the evidence.
4. If the evidence does not answer part of the question, say so explicitly. Do not fill gaps from memory.
5. Plain language; short. This is legal information, not legal advice.
Return JSON matching DraftAnswer.
```

**`claim_check.md`**
```
Claim: {claim}
Cited evidence (official text): {text_orig}
Decide whether the evidence supports the claim.
Labels: SUPPORTED (fully entailed) | PARTIAL (some but not all) | UNSUPPORTED (not in evidence) | CONTRADICTED.
Return JSON: {"label": ..., "rationale": "<=25 words"}.
Judge strictly from the evidence text; ignore outside knowledge.
```

---

## 8. Evaluation (M6)

### 8.1 Benchmark: `LegalQA-BD` (build with tooling + human verification)

| Axis | Values |
|---|---|
| Question type | single-section · multi-section same-act · **cross-act** · **unanswerable/out-of-scope** |
| Language mode | Bangla · English · mixed/code-switched |
| Difficulty | easy · medium · hard |

- Target ≥ 400 questions (≥ 100 per question type), each with gold `record_id`s, gold answer summary, and type/language/difficulty tags. Unanswerable items have no gold record and an expected-abstain flag.
- `build_questions.py`: LLM drafts questions from sampled sections (and from linked section pairs for cross-act items, using `edges.jsonl`); **a human (ideally a law student/expert) verifies every dev/test item** or at minimum a stratified ≥ 30% sample with reported agreement.
- **Split by section, not by question**, to avoid leakage: sections used to generate dev questions must not generate test questions. Suggested 40% dev / 60% test.
- Include some unanswerable items about covered topics that the corpus does not address (harder than obviously off-topic ones).

### 8.2 Metrics

| Family | Metrics |
|---|---|
| Retrieval | Recall@{1,5,10}, MRR, nDCG@10 at section level; **cross-act recall** (all gold acts hit) |
| Citation | Citation precision/recall vs. gold sections; **hallucinated-citation rate** (cited section absent from corpus or ledger); unsupported-citation rate |
| Faithfulness | Claim-level support rate (LLM judge, validated on human sample) |
| Answer quality | Rubric score vs. gold answer (LLM judge + human sample for agreement) |
| Abstention | False-accept rate, coverage, abstention precision/recall on unanswerable; risk–coverage curve |
| Bilingual | Bangla vs. English parity gap on every metric; language-drift rate (answer language ≠ query language) |
| Provenance | Share of cited evidence relying on translated side; correlation of translation_risk with judged errors |
| Cost | Latency, LLM calls, tokens per query |

Report bootstrap 95% CIs and paired significance tests for system comparisons. Use a judge model from a **different family** than the generator; validate judge–human agreement (Cohen's κ) on a sample.

### 8.3 Experiments

- **E1 Baselines:** B0–B6 vs. Full system.
- **E2 Retrieval side (H1):** `retrieval_side ∈ {orig, trans, both}` × query language.
- **E3 Ablations (H2, H3):** Full − router · − walker · − definitions attach · − verifier · − provenance audit · − gate.
- **E4 Calibration (H4):** risk–coverage, false-accept vs. α on test.
- **E5 Translation risk (H5):** Spearman ρ vs. human labels; accuracy stratified by risk decile.
- **E6 Error analysis:** categorize 50 failures (routing, retrieval, graph, reasoning, verification, data gap).

Every experiment script must be resumable (cache LLM calls), write results to `reports/`, and emit LaTeX-ready tables.

---

## 9. Milestones and acceptance criteria

**M0 — Bootstrap**
- [ ] `pyproject.toml`, ruff, pytest, `.env.example`, Makefile (`make setup test lint`)
- [ ] LLM provider abstraction (`base.py`) with Gemini implementation and an Ollama stub; SQLite call cache; token/latency logging
- [ ] `configs/default.yaml` loads into a typed config object

**M1 — Data layer**
- [ ] `records.jsonl` for all 2,389 records; counts match §3
- [ ] `reports/data_report.md` (see §5.1) including Schedules check and `source_language` distribution
- [ ] `chunks.jsonl` with contextual headers; provisos/explanations stay attached
- [ ] `translation_risk.jsonl` + human-label CSV template
- [ ] Tests: schema validation, null-semantics, digit normalization, `record_id` uniqueness

**M2 — Retrieval and simple baselines**
- [ ] BM25 (bn, en), dense (FAISS), hybrid RRF, reranker; `retrieval_side` flag works
- [ ] B0–B5 runnable; 50-question pilot set (hand-written or drafted) with Recall@k table
- [ ] Embedding model choice justified by dev pilot numbers

**M3 — Reference graph**
- [ ] `edges.jsonl` + `graph.pkl`; unresolved refs logged
- [ ] Edge audit report (100 sampled edges, precision reported)
- [ ] `walk.py` with depth/budget limits and unit tests (cycles, cross-act edges)

**M4 — Agent graph without verifier (B6)**
- [ ] LangGraph with query_analyst, parallel act_retriever, xref_walker, curator, rewrite loop, reasoner, finalize
- [ ] Clarify and abstain paths work; per-query JSON trace saved
- [ ] CLI: `python -m bdlegal.app.cli "প্রশ্ন..."` prints answer + citations + trace path

**M5 — Verifier, provenance audit, trust gate**
- [ ] Deterministic checks unit-tested (fake citations must be caught)
- [ ] Claim entailment + cross-lingual consistency + translation-risk audit
- [ ] Trust model trained on dev; threshold selected; risk–coverage plot generated
- [ ] Revise loop bounded (≤ 2)

**M6 — Benchmark and full evaluation**
- [ ] `LegalQA-BD` dev/test files with section-level split and human verification log
- [ ] E1–E6 executed; tables and figures in `reports/`
- [ ] Judge–human agreement reported

**M7 — Interfaces and release**
- [ ] FastAPI `/ask` (returns answer, citations, decision, trace id) and minimal UI (Gradio or Streamlit) showing citations, official snippets, and abstention reasons
- [ ] README with exact reproduction commands; seeds, versions, and cache policy documented
- [ ] Release checklist: dataset license/attribution, disclaimer text, known limitations

---

## 10. Configuration sketch (`configs/default.yaml`)

```yaml
seed: 42
data: {raw: data/raw/all_laws.json, glossary: data/glossary/legal_terms.csv}
chunking: {max_chunk_tokens: 512}
embedding: {model: BAAI/bge-m3, batch_size: 16}
reranker: {model: BAAI/bge-reranker-v2-m3, top_in: 50, top_out: 10}
retrieval: {rrf_k: 60, retrieval_side: both}
walker: {seed_k: 5, max_depth: 2, max_added: 8, min_score: 0.30}
curator: {max_ledger_items: 8, max_rewrites: 2}
reasoner: {max_regenerations: 2}
gate: {alpha: 0.10, min_support_rate: 0.8}
llm:
  provider: gemini            # gemini | ollama
  reasoner_model: ${REASONER_MODEL}
  judge_model: ${JUDGE_MODEL} # different family from reasoner where possible
  temperature: 0.0
memory: {short_term_turns: 6, long_term: false}
```

---

## 11. Testing requirements

- Unit tests for: schema/null semantics, digit normalization, `record_id` collisions, regex reference extraction (with real examples from the corpus), graph walker (cycles, budget), deterministic verifier (fabricated section numbers, missing eids), RRF fusion, side-filter logic.
- Integration test: 5 canned questions (bn/en, single-act and cross-act, one unanswerable) run end-to-end with a mocked LLM.
- CI must run without network or API keys (mock LLM + tiny fixture corpus of ~30 records).

---

## 12. Human-in-the-loop tasks (agent must not fake these)

1. Provide/approve the **translation glossary** (`legal_terms.csv`) if it exists.
2. **Legal verification** of benchmark questions and gold sections (§8.1).
3. **Human translation-quality ratings** for 100 sampled records (§5.3).
4. **Edge audit** of 100 `REFERS_TO` edges (§5.4).
5. Choose LLM providers/models and set API keys.
6. Confirm dataset license and repository for release.

## 13. Open risks to track in `QUESTIONS.md`

- Missing Schedules may limit criminal-procedure questions (bailable/cognizable classification).
- Machine-translated side may contain errors that pass similarity checks; the human-labelled sample is the only ground truth.
- LLM-as-judge bias and Bangla judging quality; keep human agreement numbers.
- Agentic pipeline cost and latency vs. single-call RAG; report both.
- Guarantee claims for abstention depend on dev-set size and exchangeability with test data; word claims accordingly.
