# 🇧🇩 BD Legal Agentic RAG

**Provenance-Aware Cross-Act Agentic RAG for Bangladeshi Law**

Answer Bangla, English, and mixed-language questions about seven Bangladeshi acts with provenance-aware citations that can be traced to exact sections.

## Covered Acts

| Code | Act |
|------|-----|
| CONST | The Constitution of the People's Republic of Bangladesh |
| CPC | The Code of Civil Procedure, 1908 |
| CRPC | The Code of Criminal Procedure, 1898 |
| COMPANIES | The Companies Act, 1994 |
| ICT | Information and Communication Technology Act, 2006 |
| LABOUR | Bangladesh Labour Act, 2006 |
| PENAL | The Penal Code, 1860 |

## Three Key Contributions

1. **Provenance-aware bilingual layer** — Uses `source_language` to anchor citations to official text; per-record translation-risk score
2. **Cross-act router + reference graph** — Routes to relevant acts, retrieves in parallel, follows cross-references
3. **Verifier + calibrated abstention** — Deterministic citation checks, claim-level entailment, trust gate

## Prerequisites

- **Python 3.11+**
- **Ollama** (free, local LLM) — [Download Ollama](https://ollama.com/download)

## Setup Instructions

### Step 1: Install Ollama and pull models

```bash
# Download and install Ollama from https://ollama.com/download
# Then pull the required models:
ollama pull llama3
ollama pull mistral
```

### Step 2: Create virtual environment and install dependencies

```bash
# Navigate to the project directory
cd "D:\varsity\8th semester\model 3"

# Create virtual environment
python -m venv venv

# Activate it (Windows)
.\venv\Scripts\activate

# Install the project in editable mode with dev dependencies
pip install -e .[dev]
```

### Step 3: Create `.env` file

```bash
# Copy the example env file
copy .env.example .env
```

The `.env` file should contain:
```
OLLAMA_BASE_URL=http://localhost:11434
REASONER_MODEL=llama3
JUDGE_MODEL=mistral
```

### Step 4: Build the data pipeline

Run these commands **in order**:

```bash
# 1. Process raw data → records.jsonl
python -m bdlegal.data.load

# 2. Chunk records → chunks.jsonl
python -m bdlegal.data.chunk

# 3. Compute translation risk scores
python -m bdlegal.data.translation_risk

# 4. Extract cross-references → edges.jsonl
python -m bdlegal.data.refs

# 5. Generate data report
python -m bdlegal.data.report

# 6. Build BM25 indexes
python -m bdlegal.retrieval.bm25 --build

# 7. Build dense (FAISS) indexes (this downloads the embedding model ~1.5GB first time)
python -m bdlegal.retrieval.dense --build

# 8. Build reference graph
python -m bdlegal.graph.build
```

Or use the Makefile shortcuts:
```bash
make build-index
make build-graph
```

## Running the Application

### CLI (Command Line)

```bash
# Single question
python -m bdlegal.app.cli "What is the punishment for theft under the Penal Code?"

# Bangla question
python -m bdlegal.app.cli "দণ্ডবিধির ৩০২ ধারায় কি শাস্তি?"

# Interactive mode
python -m bdlegal.app.cli --interactive
```

### REST API (FastAPI)

```bash
uvicorn bdlegal.app.api:app --reload --port 8000
```

Then visit: http://localhost:8000/docs

### Web UI (Gradio)

```bash
python -m bdlegal.app.ui
```

Then visit: http://localhost:7860

### Web app with accounts, chat history and memory

A React web app (in `web/`) on top of the FastAPI backend. Users sign in, and their
chats are saved, searchable and renamable. Three memory layers:

1. **Conversation memory**: the last 6 turns plus a running summary of older turns, so
   follow-ups such as "is it bailable?" are rewritten into standalone questions.
2. **User memory**: lasting facts learned from the user's own messages (e.g. "is a law
   student"), shown and editable on the Memory page. Sensitive facts (accusations, health,
   religion, money, ID numbers) are never saved.
3. **Past-chat recall**: when the user refers to an earlier chat ("last time you told me..."),
   the most similar earlier chats are found with BGE-M3 and given as background.

Memory is used only to understand the question and adapt wording. It never enters the
evidence ledger and is never cited. Data is stored in SQLite at `data/app/bdlegal.db`.

```bash
cd web && npm install && npm run build && cd ..
python run_webapp.py          # then open http://127.0.0.1:8000
```

For frontend development, run `python run_webapp.py` and `cd web && npm run dev`
(http://localhost:5173, API calls are forwarded to port 8000). The old single-page UI is
still available at `/legacy`, and `POST /api/ask` still works without an account.

## Running Tests

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_schema.py
```

## Running Evaluations

```bash
# Generate benchmark questions
python -m bdlegal.eval.build_questions

# Run baselines (B0-B6)
python -m bdlegal.eval.run_baselines

# Calibrate trust gate
python -m bdlegal.eval.calibrate
```

## Project Structure

```
├── configs/             # YAML configuration files
├── dataset/             # Raw all_laws.json (2,389 records)
├── data/
│   ├── processed/       # records.jsonl, chunks.jsonl, edges.jsonl
│   └── eval/            # Benchmark questions and human labels
├── indexes/             # BM25 and FAISS indexes (git-ignored)
├── reports/             # Data report, evaluation tables
├── src/bdlegal/
│   ├── schema.py        # Pydantic models
│   ├── data/            # Data loading, chunking, refs, translation risk
│   ├── retrieval/       # BM25, dense, hybrid, reranker
│   ├── graph/           # Reference graph building and walking
│   ├── llm/             # LLM providers (Ollama, Gemini), cache
│   ├── prompts/         # Prompt templates (.md files)
│   ├── agents/          # LangGraph nodes and state graph
│   ├── eval/            # Evaluation scripts
│   └── app/             # CLI, FastAPI, Gradio UI
└── tests/               # Unit and integration tests
```

## ⚠️ Disclaimer

This system provides **legal information only**, NOT legal advice. Always consult a qualified lawyer for advice on your specific situation.

## License

See dataset license/attribution in the original data source.
