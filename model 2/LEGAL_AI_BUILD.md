# Bangladesh Legal AI — Adversarial Multi-Agent RAG System
## Coding Agent Build Prompt (Google ADK + Gemini + Groq)

---

## ARCHITECTURE OVERVIEW

```
User Query (Bangla or English)
        ↓
[1. Language Detector + Query Router]
        ↓
[2. Retrieval Agent — Hybrid BM25 + FAISS]
        ↓
  [Evidence Ledger — shared read-only dict]
  ← agents can ONLY cite from here →
        ↓
[3a. Advocate A]        [3b. Advocate B]   ← parallel, adversarial
 Strict/literal          Broad/alternative
 interpretation          interpretation
 (Groq — Llama 3.3 70B) (Gemini 2.0 Flash)
        ↓                       ↓
      [4. Judge Agent — Gemini 2.5 Pro]
       weighs both → final cited answer
                ↓
      [5. Citation Verifier]
       checks every cited section_no
       exists in dataset — drops broken ones
                ↓
         Final Answer + Citations
```

---

## PROJECT STRUCTURE

```
legal-ai/
├── data/
│   └── all_laws.json                  # your 2,389-section dataset
├── indexes/
│   ├── faiss_index.bin                # built in Phase 1
│   ├── faiss_metadata.json            # section metadata for FAISS
│   └── bm25_corpus.pkl               # BM25 index pickle
├── agents/
│   ├── __init__.py
│   ├── retrieval_agent.py             # Phase 2
│   ├── advocate_a.py                  # Phase 3
│   ├── advocate_b.py                  # Phase 3
│   ├── judge_agent.py                 # Phase 4
│   └── citation_verifier.py          # Phase 4
├── core/
│   ├── __init__.py
│   ├── statute_graph.py              # Phase 1 — NetworkX graph
│   ├── evidence_ledger.py            # Phase 2 — shared ledger
│   ├── language_detector.py          # Phase 2 — langdetect wrapper
│   └── memory.py                     # Phase 5 — session + long-term
├── tools/
│   ├── __init__.py
│   ├── hybrid_retriever.py           # BM25 + FAISS combined
│   └── section_lookup.py             # verify section exists in dataset
├── orchestrator/
│   ├── __init__.py
│   └── root_agent.py                 # Google ADK coordinator agent
├── evaluation/
│   ├── test_questions.json           # held-out eval set
│   └── evaluate.py                   # Phase 6
├── api/
│   └── main.py                       # FastAPI server (Phase 5)
├── .env                              # API keys
├── requirements.txt
└── README.md
```

---

## PHASE 1 — StatuteGraph + Index Build

### Checkpoint: Build before any agent code. All agents depend on this.

**File: `core/statute_graph.py`**

```
TASK:
Build a NetworkX directed graph from all_laws.json.

Each NODE = one section with these attributes:
  - node_id: "{law_short}_{section_no_en}"  e.g. "PC_302", "CONST_27", "CrPC_54"
  - law_name_en
  - section_no_en
  - section_no_bn
  - section_name_en
  - section_name_bn
  - content_en
  - content_bn
  - source_language   ← "en" or "bn" (official vs machine-translated)
  - part_no_en        ← may be null — handle gracefully
  - chapter_no_en     ← may be null — handle gracefully

LAW SHORT CODES (use these as prefixes):
  - "CONST"  → The Constitution of the People's Republic of Bangladesh
  - "CPC"    → The Code of Civil Procedure, 1908
  - "CrPC"   → The Code of Criminal Procedure, 1898
  - "CA"     → The Companies Act, 1994
  - "ICT"    → Information and Communication Technology Act, 2006
  - "BLA"    → Bangladesh Labour Act, 2006
  - "PC"     → The Penal Code, 1860

EDGES — cross-references:
  Scan content_en for patterns like:
    "section 54", "Section 302", "Article 27", "under section"
  When found, add a directed edge: current_node → referenced_node
  Skip edges where the referenced node does not exist in the graph.

OUTPUT:
  - statute_graph.graphml (save to indexes/)
  - Print: total nodes, total edges, cross-references found per law
```

**File: `tools/hybrid_retriever.py`**

```
TASK:
Build and save BM25 + FAISS indexes from the graph nodes.

BM25 (rank_bm25 library):
  - Tokenize content_en of every node
  - Also index content_bn separately for Bangla queries
  - Save as indexes/bm25_corpus_en.pkl and indexes/bm25_corpus_bn.pkl
  - Save parallel list of node_ids as indexes/bm25_nodeids_en.pkl

FAISS (faiss-cpu library):
  - Embed content_en using: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    (multilingual — handles both Bangla and English queries)
  - Store embeddings as indexes/faiss_index.bin
  - Store metadata (node_id, law_name, section_no, content preview) as 
    indexes/faiss_metadata.json

HYBRID RETRIEVAL FUNCTION:
  def hybrid_retrieve(query: str, lang: str, top_k: int = 8) -> list[dict]:
    1. BM25 search → top 15 results with scores
    2. FAISS dense search → top 15 results with scores
    3. Reciprocal Rank Fusion (RRF) to merge:
       score = 1/(rank_bm25 + 60) + 1/(rank_faiss + 60)
    4. Return top_k deduplicated, sorted by RRF score
    5. Each result dict contains full node attributes

IMPORTANT:
  - null part_no / chapter_no fields must never cause KeyError
  - always return empty list (not exception) if query matches nothing
```

---

## PHASE 2 — Evidence Ledger + Language Detection

### Checkpoint: Ledger must be built before Advocate agents run.

**File: `core/evidence_ledger.py`**

```
TASK:
Implement the Evidence Ledger — the architectural hallucination guard.

class EvidenceLedger:
  - __init__: empty dict keyed by node_id
  - populate(retrieval_results: list[dict]): fills ledger from retrieval
  - get_context_for_agents() -> str:
      Formats ledger contents as a structured string for agent prompts.
      Format per section:
        [SOURCE: {node_id}]
        Law: {law_name_en}
        Section: {section_no_en} — {section_name_en}
        Official language: {source_language}
        Text: {content_en}
        ---
  - is_valid_citation(node_id: str) -> bool:
      Returns True only if node_id is in the ledger
  - to_list() -> list[dict]: returns all ledger items

RULE: This is the ONLY data passed to Advocate agents.
      No agent ever receives raw dataset access.
```

**File: `core/language_detector.py`**

```
TASK:
Detect whether a query is Bangla or English.

Use langdetect library.
def detect_language(text: str) -> str:
  Returns "bn" or "en"
  Default to "en" if detection fails or is uncertain
  Handle mixed-language queries: if any Bangla Unicode characters
  (range \u0980-\u09FF) detected → return "bn"
```

---

## PHASE 3 — Advocate Agents (Google ADK)

### Checkpoint: Both advocates must run in parallel and ONLY use Evidence Ledger.

**File: `agents/advocate_a.py`**

```
TASK:
Build Advocate A using Google ADK LlmAgent with Groq backend.

MODEL: Use Groq API with model "llama-3.3-70b-versatile"
  Configure via: model="groq/llama-3.3-70b-versatile" in ADK
  or use LiteLLM integration: "litellm/groq/llama-3.3-70b-versatile"

ROLE: Strict/literal legal interpreter
  This agent argues the most textually faithful interpretation
  of the retrieved sections. It favors narrow readings, exact
  statutory language, and explicit provisions only.

SYSTEM PROMPT (use this exactly):
"""
You are Advocate A — a strict legal interpreter.
Your job is to argue the most literal, textually faithful interpretation
of the legal sections provided in the Evidence Ledger below.

RULES YOU MUST FOLLOW:
1. You may ONLY cite sections that appear in the Evidence Ledger.
2. Every claim must reference a specific [SOURCE: node_id] from the ledger.
3. Do not introduce any legal knowledge not found in the ledger.
4. Argue for the narrowest, most explicit reading of the law.
5. If evidence is insufficient to answer, say so explicitly.

FORMAT YOUR RESPONSE AS:
INTERPRETATION: [1-2 sentence strict interpretation]
ARGUMENTS:
  - [argument 1] [SOURCE: node_id]
  - [argument 2] [SOURCE: node_id]
CITED SECTIONS: [comma-separated node_ids used]
CONFIDENCE: [HIGH/MEDIUM/LOW] — [one sentence reason]
"""

TOOL: Give this agent one tool:
  get_evidence_ledger() → returns formatted ledger string
  (this is the only data access it gets)

INPUT: user query + populated ledger
OUTPUT: structured response following the format above
```

**File: `agents/advocate_b.py`**

```
TASK:
Build Advocate B using Google ADK LlmAgent with Gemini Flash.

MODEL: "gemini-2.0-flash"

ROLE: Broad/purposive legal interpreter
  This agent argues a broader, purposive interpretation —
  the spirit and intent of the law, reasonable extensions,
  and how sections interact with each other.

SYSTEM PROMPT (use this exactly):
"""
You are Advocate B — a purposive legal interpreter.
Your job is to argue the broader intent and spirit of the legal
sections provided in the Evidence Ledger below.

RULES YOU MUST FOLLOW:
1. You may ONLY cite sections that appear in the Evidence Ledger.
2. Every claim must reference a specific [SOURCE: node_id] from the ledger.
3. Do not introduce any legal knowledge not found in the ledger.
4. Argue for how sections interact, their purpose, and reasonable scope.
5. If evidence is insufficient to answer, say so explicitly.

FORMAT YOUR RESPONSE AS:
INTERPRETATION: [1-2 sentence purposive interpretation]
ARGUMENTS:
  - [argument 1] [SOURCE: node_id]
  - [argument 2] [SOURCE: node_id]
CITED SECTIONS: [comma-separated node_ids used]
CONFIDENCE: [HIGH/MEDIUM/LOW] — [one sentence reason]
"""

TOOL: Same get_evidence_ledger() tool as Advocate A.
INPUT: user query + populated ledger
OUTPUT: structured response following the format above
```

**ADK Parallel Runner — in `orchestrator/root_agent.py`**

```
TASK:
Run Advocate A and Advocate B in PARALLEL using ADK ParallelAgent.

from google.adk.agents import ParallelAgent

advocate_parallel = ParallelAgent(
    name="AdvocatePanel",
    sub_agents=[advocate_a, advocate_b]
)

Both agents receive the same query + ledger context.
Collect both outputs before passing to Judge.
```

---

## PHASE 4 — Judge Agent + Citation Verifier

### Checkpoint: Judge receives BOTH advocate outputs. Verifier runs after Judge.

**File: `agents/judge_agent.py`**

```
TASK:
Build Judge Agent using Google ADK LlmAgent with Gemini 2.5 Pro.

MODEL: "gemini-2.5-pro"

ROLE: Neutral arbiter — synthesizes final answer from both advocates.

SYSTEM PROMPT (use this exactly):
"""
You are the Judge — a neutral legal arbiter.
You have received two legal interpretations of the same query.
Your job is to weigh both arguments and produce the final answer.

INPUTS YOU WILL RECEIVE:
- The user's original question
- Advocate A's strict interpretation + arguments + citations
- Advocate B's purposive interpretation + arguments + citations
- The Evidence Ledger (ground truth — the only valid sources)

YOUR TASK:
1. Evaluate which arguments are better supported by the Evidence Ledger.
2. Where both advocates agree — state this clearly.
3. Where they disagree — explain why one reading is stronger.
4. Produce a final plain-language answer a non-lawyer can understand.
5. List ONLY citations that appear in the Evidence Ledger.
6. Flag if evidence was insufficient: "NOTE: The retrieved sections
   do not fully address this question."

OUTPUT FORMAT:
FINAL ANSWER: [plain language answer, 2-5 sentences]
LEGAL BASIS:
  - [point 1] [SOURCE: node_id]
  - [point 2] [SOURCE: node_id]
INTERPRETATION ADOPTED: [STRICT / PURPOSIVE / COMBINED]
REASON: [one sentence on why]
OFFICIAL SOURCES: [list which node_ids have source_language="en" vs "bn"]
CITATIONS: [final list of node_ids used]
"""

INPUT: query + advocate_a_output + advocate_b_output + ledger
OUTPUT: structured final answer
```

**File: `agents/citation_verifier.py`**

```
TASK:
Post-processing step — NOT an LLM agent. Pure Python function.

def verify_citations(judge_output: str, ledger: EvidenceLedger) -> dict:
  1. Parse all node_ids from judge_output CITATIONS field
  2. For each node_id:
     a. Check ledger.is_valid_citation(node_id) → True/False
     b. Check section actually exists in dataset (section_lookup tool)
     c. Check source_language — flag if machine-translated
  3. Return:
     {
       "verified_citations": [...],   # citations that passed
       "dropped_citations": [...],    # not in ledger or dataset
       "flagged_citations": [...],    # machine-translated (source_language="bn" for law originally in bn)
       "final_answer": str,           # judge answer with unverified citations removed
       "citation_score": float        # verified / total
     }

File: tools/section_lookup.py
  def section_exists(node_id: str, dataset_path: str) -> bool:
    Loads dataset, checks if node_id matches any record.
    Cache dataset in memory on first call.
```

---

## PHASE 5 — Orchestrator + Memory + API

**File: `orchestrator/root_agent.py`**

```
TASK:
Wire everything into one Google ADK SequentialAgent.

from google.adk.agents import SequentialAgent, LlmAgent, ParallelAgent

Flow:
  SequentialAgent(
    name="LegalAI_Orchestrator",
    sub_agents=[
      retrieval_agent,       # Phase 2 — populates ledger
      advocate_parallel,     # Phase 3 — A and B run in parallel
      judge_agent,           # Phase 4 — synthesizes answer
    ]
  )

Citation Verifier runs as a post-processing tool after the sequence.

SESSION STATE (pass through ADK session):
  - query
  - detected_language
  - evidence_ledger (populated by retrieval_agent)
  - advocate_a_output
  - advocate_b_output
  - judge_output
  - verified_result
```

**File: `core/memory.py`**

```
TASK:
Implement two-tier memory.

SHORT-TERM (within session):
  - Store last 5 turns as list of {query, answer} dicts
  - Prepend to each new query's context: "Previous turns: ..."
  - Use ADK session state for this

LONG-TERM (across sessions):
  - SQLite database: memory.db
  - Table: sessions(id, timestamp, query, summary, cited_sections)
  - After each session: summarize the conversation using Gemini Flash
    (1-2 sentence summary + list of sections cited)
  - On new session: retrieve last 3 relevant summaries by keyword match
    and prepend as context
```

**File: `api/main.py`**

```
TASK:
FastAPI server with two endpoints.

POST /query
  Input: {"query": str, "session_id": str}
  Flow: detect language → retrieve → advocate parallel → judge → verify
  Output: {
    "answer": str,
    "citations": [...],
    "interpretation": "STRICT|PURPOSIVE|COMBINED",
    "confidence": "HIGH|MEDIUM|LOW",
    "dropped_citations": [...],
    "flagged_machine_translated": [...],
    "language_detected": "en|bn"
  }

GET /health
  Returns: {"status": "ok", "index_loaded": bool, "sections_indexed": int}

Run with: uvicorn api.main:app --reload
```

---

## PHASE 6 — Evaluation

**File: `evaluation/test_questions.json`**

```
TASK:
Create 30 held-out test questions covering all 7 acts.

Structure:
[
  {
    "id": "q001",
    "question_en": "What is the punishment for murder under Bangladeshi law?",
    "question_bn": "বাংলাদেশের আইনে হত্যার শাস্তি কী?",
    "expected_sections": ["PC_302", "PC_303"],
    "expected_act": "The Penal Code, 1860",
    "type": "single_act"
  },
  {
    "id": "q002",
    "question_en": "Can police arrest without warrant and what are the constitutional rights of the accused?",
    "expected_sections": ["CrPC_54", "CONST_33", "CONST_35"],
    "type": "cross_act"   ← tests cross-act retrieval
  }
]

Include at least:
  - 10 single-act questions (2 per act for 5 acts)
  - 10 cross-act questions spanning 2+ acts
  - 5 Bangla-language questions
  - 5 ambiguous questions (insufficient evidence expected)
```

**File: `evaluation/evaluate.py`**

```
TASK:
Run evaluation and produce metrics.

METRICS TO COMPUTE:
1. Citation Precision: cited sections that are correct / total cited
2. Citation Recall: correct sections retrieved / expected sections
3. Hallucination Rate: dropped_citations / total_citations across all queries
4. Cross-act Retrieval: precision/recall on cross_act type questions only
5. Language Handling: accuracy on Bangla questions vs English questions

BASELINES TO COMPARE:
  - Baseline A: Plain Gemini 2.5 Pro, no RAG (direct answer)
  - Baseline B: Single-agent RAG (retrieve + one LLM call, no advocates)
  - Your system: Full adversarial multi-agent pipeline

Output: evaluation_results.json + print summary table
```

---

## ENVIRONMENT SETUP

**File: `requirements.txt`**

```
google-adk>=1.0.0
google-generativeai>=0.8.0
groq>=0.9.0
faiss-cpu>=1.7.4
rank-bm25>=0.2.2
sentence-transformers>=3.0.0
networkx>=3.0
langdetect>=1.0.9
fastapi>=0.110.0
uvicorn>=0.29.0
python-dotenv>=1.0.0
numpy>=1.26.0
sqlite3  # stdlib
```

**File: `.env`**

```
GOOGLE_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
GOOGLE_GENAI_USE_VERTEXAI=FALSE
DATASET_PATH=data/all_laws.json
INDEX_DIR=indexes/
MEMORY_DB=memory.db
```

---

## BUILD ORDER FOR CODING AGENT

```
STEP 1:  core/statute_graph.py          → build graph, save graphml
STEP 2:  tools/hybrid_retriever.py      → build BM25 + FAISS, save indexes
         VERIFY: print node count = 2389, indexes exist in indexes/

STEP 3:  core/evidence_ledger.py        → ledger class
STEP 4:  core/language_detector.py      → language detection util
STEP 5:  tools/section_lookup.py        → section existence checker

STEP 6:  agents/advocate_a.py           → Groq/Llama advocate
STEP 7:  agents/advocate_b.py           → Gemini Flash advocate
         VERIFY: run each advocate standalone with a test query + mock ledger

STEP 8:  agents/judge_agent.py          → Gemini Pro judge
STEP 9:  agents/citation_verifier.py    → pure Python verifier
         VERIFY: end-to-end single query test (no API server yet)

STEP 10: core/memory.py                 → SQLite long-term + session memory
STEP 11: orchestrator/root_agent.py     → wire ADK SequentialAgent + ParallelAgent
         VERIFY: full pipeline test with 3 queries

STEP 12: api/main.py                    → FastAPI server
         VERIFY: POST /query with curl

STEP 13: evaluation/test_questions.json → write 30 test questions
STEP 14: evaluation/evaluate.py         → run eval vs 2 baselines
         VERIFY: print metrics table
```

---

## ARCHITECTURE CHECKPOINTS

After each step, the coding agent must verify:

| Step | Verification |
|------|-------------|
| Step 2 | `len(graph.nodes) == 2389`, FAISS index file exists |
| Step 7 | Advocate A/B output contains `CITED SECTIONS:` field |
| Step 9 | Citation verifier drops any node_id not in ledger |
| Step 11 | ParallelAgent runs both advocates in one call |
| Step 12 | `/health` returns `sections_indexed: 2389` |
| Step 14 | Hallucination rate < baseline B |

---

## KEY ARCHITECTURAL RULES (never violate these)

1. **Advocate agents NEVER receive the raw dataset** — only the Evidence Ledger
2. **Evidence Ledger is populated ONCE per query** by the Retrieval Agent
3. **Citation Verifier is always the last step** — no citation reaches the user unverified
4. **Null fields** (part_no, chapter_no) must never cause exceptions — always use `.get(field, None)`
5. **source_language field** must be surfaced in every citation — flag machine-translated sections
6. **Bangla queries** route to BM25 Bangla index first, then FAISS (multilingual model handles both)
7. **Memory summarization** uses Gemini Flash (cheap) — never Gemini Pro (save cost for Judge only)
