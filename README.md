# Bilingual Legal Question Answering for Bangladeshi Law

Final-year thesis project: retrieval-augmented systems that answer questions about
Bangladeshi statutory law in Bangla and English, with section-level citations.

| Folder | What it is |
| --- | --- |
| [`final version dataset/`](final%20version%20dataset/) | The bilingual (Bangla–English), section-level dataset of seven Bangladeshi Acts, with its datasheet and licence |
| [`model 1/`](model%201/) | First prototype: hybrid BM25 + dense retrieval with a multi-agent pipeline |
| [`model 2/`](model%202/) | **System B**: adversarial multi-agent RAG (two advocates and a judge) |
| [`model 3/`](model%203/) | **System A**: BDLegalRAG, an agentic LangGraph pipeline with a verifier and trust gate, and a web app with accounts, chat history and memory |
| [`latex book/`](latex%20book/) | The thesis (`main.tex`), its figures and the PlantUML diagram sources |

Each model folder has its own README with setup steps.

## Not included in this repository

- **API keys.** Copy each folder's `.env.example` to `.env` and fill in your own keys.
- **Search indexes and processed data.** They are rebuilt from the dataset; see each
  model's README (for System A: `make build-index` and `make build-graph`).
- **Virtual environments and `node_modules`.** Install with `pip` / `npm install`.


