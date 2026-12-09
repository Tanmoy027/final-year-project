from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool
from tools.hybrid_retriever import hybrid_retrieve
from core.evidence_ledger import EvidenceLedger
from core.language_detector import detect_language
from core.llm_client import adk_model

def run_retrieval(query: str) -> dict:
    """Runs retrieval pipeline: detect language, hybrid retrieve, populate ledger."""
    lang = detect_language(query)
    results = hybrid_retrieve(query, lang=lang, top_k=8)
    ledger = EvidenceLedger()
    ledger.populate(results)
    return {
        'language': lang,
        'ledger': ledger,
        'num_results': len(results)
    }

def retrieve_and_populate(query: str, state: dict) -> str:
    """ADK tool function for retrieval. Stores results in state."""
    result = run_retrieval(query)
    state['detected_language'] = result['language']
    state['evidence_ledger'] = result['ledger']
    return f"Retrieved {result['num_results']} sections. Language: {result['language']}"

RETRIEVAL_SYSTEM_PROMPT = '''You are a legal document retrieval agent.
Your job is to retrieve relevant legal sections for the user's query.
Use the retrieve_sections tool with the user's query to find relevant legal provisions.
After retrieval, report how many sections were found.'''

retrieval_tool = FunctionTool(func=retrieve_and_populate)

retrieval_agent = LlmAgent(
    name="RetrievalAgent",
    model=adk_model("judge"),
    instruction=RETRIEVAL_SYSTEM_PROMPT,
    tools=[retrieval_tool],
)
