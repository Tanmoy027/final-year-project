# Bangladesh Legal AI — Adversarial Multi-Agent RAG System

An advanced legal AI system powered by an adversarial multi-agent RAG (Retrieval-Augmented Generation) architecture, specifically designed to answer complex legal questions across 7 core acts of Bangladesh.

## Architecture

The system utilizes an **Adversarial Multi-Agent** framework:
- **Two Advocates**: Two opposing AI agents debate the legal interpretation of retrieved documents against the query. One advocate argues for a specific interpretation or citation, while the other critically reviews and argues against it if flawed.
- **Judge Agent**: A final judge agent synthesizes the arguments from the two advocates, verifies citations against the retrieved context to minimize hallucination, and delivers the final reasoned answer.

```
                   +-------------------+
                   |   User Query      |
                   +---------+---------+
                             |
                   +---------v---------+
                   |   Retriever       |
                   | (FAISS + BM25)    |
                   +---------+---------+
                             |
         +-------------------+-------------------+
         |                                       |
+--------v--------+                     +--------v--------+
| Advocate 1 (Pro)| <--- Debate --->    | Advocate 2 (Con)|
| (Drafts answer) |                     | (Critiques)     |
+--------+--------+                     +--------+--------+
         |                                       |
         +-------------------+-------------------+
                             |
                   +---------v---------+
                   |   Judge Agent     |
                   | (Final Synthesis) |
                   +-------------------+
```

## Setup Instructions

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables**:
   All three agents use the OpenAI-compatible tokens.bd API (see `core/llm_client.py`).
   Set these in `.env`:
   ```env
   TOKENS_API_KEY=your_tokens_bd_key
   TOKENS_BASE_URL=https://tokens.bd/v1
   LLM_PROVIDER=tokens
   ADVOCATE_A_MODEL=z-ai/glm-5.3-flash
   ADVOCATE_B_MODEL=minimax-m3.1-flash
   JUDGE_MODEL=deepseek-ai/deepseek-v4.1-flash-1017
   ```
   Agent prompts (plain-language style) live in `core/prompts.py`.

3. **Build Indexes**:
   Make sure the dataset is located at `data/all_laws.json`. Then run the indexing script (assuming it's provided in your project):
   ```bash
   python scripts/build_index.py
   ```

## Usage

### API Endpoints
The system runs a FastAPI server. Start the server using:
```bash
uvicorn api.main:app --reload
```

### Example Request
```bash
curl -X POST http://localhost:8000/api/query \
     -H "Content-Type: application/json" \
     -d '{"query": "What is the punishment for murder?"}'
```

## Tech Stack
- **Language**: Python
- **LLM Integrations**: Google Generative AI (Gemini), Groq, LiteLLM
- **Retrieval**: FAISS (dense), Rank-BM25 (sparse), Sentence-Transformers
- **Framework**: FastAPI
- **Other Tools**: NetworkX (graphing), Langdetect (language detection), Numpy
