"""FastAPI backend + web frontend for BD Legal Agentic RAG (§M7).

Endpoints:
    GET  /          — the React web app (web/dist), or the legacy page if not built
    GET  /legacy    — the original single-page HTML frontend
    POST /api/ask   — answer a legal question (JSON, no account needed)
    /api/auth, /api/conversations, /api/chat, /api/memories
                    — accounts, chat history and memory (see bdlegal.webapp.routes)
    GET  /health    — health check
"""

from __future__ import annotations

import logging
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger("bdlegal.api")

STATIC_DIR = Path(__file__).parent / "static"
WEB_DIST_DIR = Path(__file__).resolve().parents[3] / "web" / "dist"


def _prewarm():
    """Pre-warm retriever and model in background on server startup."""
    try:
        from bdlegal.agents.retrieve import _get_hybrid_retriever
        hr = _get_hybrid_retriever()
        _ = hr.dense.model  # touches sentence-transformer so weights load into memory
        logger.info("[OK] Retriever and embedding models pre-warmed.")
    except Exception as e:
        logger.warning(f"[!] Prewarm note: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from bdlegal.webapp import db as webapp_db

    webapp_db.init_db()
    # Pre-warm model in background thread so startup isn't delayed
    threading.Thread(target=_prewarm, daemon=True).start()
    yield


app = FastAPI(
    title="BD Legal Agentic RAG API",
    description="Answer questions about Bangladeshi law with provenance-aware citations",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "This is legal information only, NOT legal advice. "
    "Consult a qualified lawyer for advice on your specific situation."
)

# ── Static files ────────────────────────────────────────────
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if (WEB_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIST_DIR / "assets")), name="web-assets")

# ── Web app API (accounts, chat history, memory) ────────────
from bdlegal.webapp.routes import router as webapp_router  # noqa: E402

app.include_router(webapp_router)


# ── Models ──────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    session_id: str | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list = []
    decision: str = "abstain"
    trace_id: str = ""
    disclaimer: str = DISCLAIMER


# ── Routes ──────────────────────────────────────────────────
@app.get("/")
def index():
    """Serve the React web app if it has been built, else the legacy page."""
    web_index = WEB_DIST_DIR / "index.html"
    if web_index.is_file():
        return FileResponse(str(web_index), media_type="text/html")
    return legacy_index()


@app.get("/legacy")
def legacy_index():
    """Serve the original single-page HTML frontend."""
    html = STATIC_DIR / "index.html"
    if html.is_file():
        return FileResponse(str(html), media_type="text/html")
    return {"message": "BD Legal RAG API — visit /docs for the API reference."}


@app.post("/api/ask", response_model=QueryResponse)
def ask(request: QueryRequest):
    """Run the agentic RAG pipeline on the user's query.
    
    Defined as synchronous `def` so FastAPI automatically executes it
    in the anyio worker threadpool without blocking the event loop.
    """
    from bdlegal.agents.graph import graph

    session_id = request.session_id or str(uuid.uuid4())
    initial_state = {
        "session_id": session_id,
        "user_query": request.query,
        "history": [],
        "candidates": [],
        "ledger": [],
        "retrieval_iter": 0,
        "regen_iter": 0,
        "plan": None,
        "draft": None,
        "verification": None,
        "final": None,
        "trace": [],
    }

    try:
        result = graph.invoke(initial_state)
        final = result.get("final")

        if final is None:
            return QueryResponse(
                answer="Unable to process the query.",
                citations=[],
                decision="abstain",
                trace_id=session_id,
                disclaimer=DISCLAIMER,
            )

        return QueryResponse(
            answer=final.answer_text if hasattr(final, "answer_text") else final.get("answer_text", ""),
            citations=final.citations if hasattr(final, "citations") else final.get("citations", []),
            decision=final.decision if hasattr(final, "decision") else final.get("decision", ""),
            trace_id=final.trace_id if hasattr(final, "trace_id") else final.get("trace_id", ""),
            disclaimer=DISCLAIMER,
        )
    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        return QueryResponse(
            answer=f"Error processing your query: {e}",
            citations=[],
            decision="abstain",
            trace_id=session_id,
            disclaimer=DISCLAIMER,
        )


@app.post("/ask", response_model=QueryResponse)
def ask_legacy(request: QueryRequest):
    """Legacy endpoint — delegates to ask()."""
    return ask(request)


@app.get("/health")
def health():
    return {"status": "ok", "service": "bd-legal-agentic-rag"}


# ── Client-side routes of the React app (must be registered last) ──
_SPA_ROUTES = ("login", "register", "c", "memory", "settings")


@app.get("/{full_path:path}", include_in_schema=False)
def spa_fallback(full_path: str):
    first = full_path.split("/", 1)[0]
    web_index = WEB_DIST_DIR / "index.html"
    if first in _SPA_ROUTES and web_index.is_file():
        return FileResponse(str(web_index), media_type="text/html")
    candidate = (WEB_DIST_DIR / full_path).resolve()
    if candidate.is_relative_to(WEB_DIST_DIR.resolve()) and candidate.is_file():
        return FileResponse(str(candidate))
    raise HTTPException(status_code=404, detail="Not found")
