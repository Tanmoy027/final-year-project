"""BD Legal Agentic RAG package."""

from pathlib import Path

from dotenv import load_dotenv

# The project's .env wins over old OS environment variables (for example a stale
# TOKENS_API_KEY set in Windows), so updating .env is always enough.
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)
