# Explainable Legal AI Assistant — Bangladeshi Law

A Retrieval-Augmented Generation (RAG) system with a multi-agent pipeline for answering questions about Bangladeshi law. Features hybrid BM25 + dense retrieval, bilingual support (English/Bangla), and conversational memory.

## Features

- **Bilingual RAG**: Retrieves and answers in both English and Bangla
- **Hybrid Retrieval**: BM25 (sparse) + FAISS (dense) with Reciprocal Rank Fusion
- **Multi-Agent Pipeline**: Query Classifier → Retrieval → Citation Verification → Legal Reasoning
- **Explainable**: Every answer is grounded in retrieved statutory text with exact act/section citations
- **Conversational Memory**: Short-term (within session) + long-term (cross-session) memory
- **6 Acts Covered**:
  - The Penal Code, 1860
  - The Code of Criminal Procedure, 1898
  - The Code of Civil Procedure, 1908
  - Information and Communication Technology Act, 2006
  - Bangladesh Labour Act, 2006
  - The Companies Act, 1994

## Project Structure

```
├── dataset/                    # Legal corpus (JSON files, one per act)
├── src/
│   ├── config.py               # Central configuration
│   ├── corpus.py               # Corpus loading & Document model
│   ├── retrieval.py            # Hybrid retrieval engine
│   ├── agents.py               # LangGraph multi-agent pipeline
│   ├── memory.py               # Conversational memory
│   └── evaluate.py             # Evaluation module
├── indexes/                    # Auto-generated: FAISS + BM25 indexes
├── sessions/                   # Auto-generated: Session memory files
├── app.py                      # Main application entry point (Interactive CLI)
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set your GEMINI_API_KEY
```

> **Note**: This project works perfectly with the free tier Gemini API key (`gemini-2.5-flash`). Ensure you have a valid `GEMINI_API_KEY` set in your `.env` file to use the agent pipeline.

## Running the Application

To run the full end-to-end Legal AI Assistant, simply execute the main application script:

```bash
python app.py
```

This will launch an interactive CLI. The first time you run it, it may take a few minutes to download the embedding models and build the BM25/FAISS indexes from the legal corpus.

After initialization, you can interact with the bot in either English or Bangla. The agent will retrieve relevant legal documents, synthesize an answer, and provide verified section citations.

## Tech Stack

| Component | Technology |
|-----------|------------|
| Agent Pipeline | LangGraph (StateGraph) |
| Sparse Retrieval | rank_bm25 (BM25Okapi) |
| Dense Retrieval | FAISS + sentence-transformers |
| Embedding Model | intfloat/multilingual-e5-large |
| LLM Backend | Google Gemini (via API) |
| Language | Python 3.11+ |

## Architecture

```
User Query
    │
    ▼
┌──────────────────┐
│ Query Classifier │ ← Gemini: detects language + classifies intent
└────────┬─────────┘
         │
    ┌────┴─────┐
    ▼          ▼
┌────────┐  ┌───────────┐
│Retrieve│  │Out-of-scope│
└────┬───┘  └─────┬─────┘
     │            │
     ▼            ▼
┌──────────┐   (polite
│ Verify   │   redirect)
│Citations │
└────┬─────┘
     ▼
┌──────────────┐
│Legal Reasoning│ ← Gemini: synthesises answer from verified docs
└────┬─────────┘
     ▼
┌────────────────┐
│Post-Verify     │ ← Function: strips unsupported citations
│Citations       │
└────┬───────────┘
     ▼
  Final Answer (with bilingual citations)
```

## License

Academic project — 8th Semester.
