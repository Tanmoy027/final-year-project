"""
Central configuration for the Legal AI Assistant.

All paths and model names are configurable via environment variables,
with sensible defaults for local development.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()

# ── Project root (one level up from src/) ──────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Dataset ────────────────────────────────────────────────────────────────────
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "dataset"))

# ── Indexes (FAISS + BM25 pickles) ────────────────────────────────────────────
INDEX_DIR = Path(os.getenv("INDEX_DIR", PROJECT_ROOT / "indexes"))
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# ── Session storage (conversational memory) ───────────────────────────────────
SESSION_DIR = Path(os.getenv("SESSION_DIR", PROJECT_ROOT / "sessions"))
SESSION_DIR.mkdir(parents=True, exist_ok=True)

# ── Embedding model ───────────────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")

# ── Gemini LLM ─────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# ── Retrieval parameters ──────────────────────────────────────────────────────
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "10"))
RRF_K = int(os.getenv("RRF_K", "60"))                # RRF constant
BM25_TOP_N = int(os.getenv("BM25_TOP_N", "30"))       # BM25 candidates before fusion
FAISS_TOP_N = int(os.getenv("FAISS_TOP_N", "30"))      # FAISS candidates before fusion
CROSS_LANG_THRESHOLD = float(os.getenv("CROSS_LANG_THRESHOLD", "0.3"))

# ── Memory parameters ─────────────────────────────────────────────────────────
SHORT_TERM_WINDOW = int(os.getenv("SHORT_TERM_WINDOW", "6"))
MAX_HISTORY_TOKENS = int(os.getenv("MAX_HISTORY_TOKENS", "2000"))

# ── Bangla Unicode range for language detection ───────────────────────────────
BANGLA_RANGE_START = 0x0980
BANGLA_RANGE_END = 0x09FF
BANGLA_CHAR_THRESHOLD = 0.15  # fraction of chars that must be Bangla
