from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import os, sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'), override=True)

from orchestrator.root_agent import run_pipeline
from core.memory import ShortTermMemory, LongTermMemory

app = FastAPI(title="Bangladesh Legal AI", version="1.0.0")

# Memory instances
short_term_memories = {}  # session_id -> ShortTermMemory
long_term_memory = LongTermMemory()

class QueryRequest(BaseModel):
    query: str
    session_id: str = "default"

class QueryResponse(BaseModel):
    answer: str
    citations: list
    interpretation: str
    confidence: str
    dropped_citations: list
    flagged_machine_translated: list
    language_detected: str
    advocate_a_output: str = ""
    advocate_b_output: str = ""
    citation_score: float = 0.0

@app.post("/query", response_model=QueryResponse)
async def query_legal(request: QueryRequest):
    # Get or create short-term memory for session
    if request.session_id not in short_term_memories:
        short_term_memories[request.session_id] = ShortTermMemory()
    stm = short_term_memories[request.session_id]
    
    # Get context from memory
    short_context = stm.get_short_term_context()
    long_context = long_term_memory.get_relevant_sessions(request.query)
    
    # Build enhanced query with memory context
    enhanced_query = request.query
    if short_context:
        enhanced_query = f"Previous conversation context:\n{short_context}\n\nCurrent question: {request.query}"
    
    # Run pipeline
    result = run_pipeline(enhanced_query)
    
    # Store in memory
    stm.add_turn(request.query, result['answer'])
    long_term_memory.save_session(
        session_id=request.session_id,
        query=request.query,
        summary=result['answer'][:200],
        cited_sections=result['citations']
    )
    
    return QueryResponse(
        answer=result['answer'],
        citations=result['citations'],
        interpretation=result['interpretation'],
        confidence=result.get('confidence', 'MEDIUM'),
        dropped_citations=result['dropped_citations'],
        flagged_machine_translated=result['flagged_machine_translated'],
        language_detected=result['language_detected'],
        advocate_a_output=result.get('advocate_a_output', ''),
        advocate_b_output=result.get('advocate_b_output', ''),
        citation_score=result.get('citation_score', 0.0)
    )

@app.get("/health")
async def health():
    try:
        from tools.hybrid_retriever import _FAISS_INDEX, _FAISS_METADATA
        index_loaded = _FAISS_INDEX is not None
        sections = len(_FAISS_METADATA) if _FAISS_METADATA else 0
    except Exception:
        index_loaded = False
        sections = 0
    return {"status": "ok", "index_loaded": index_loaded, "sections_indexed": sections}

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'index.html')
    with open(html_path, 'r', encoding='utf-8') as f:
        return f.read()
