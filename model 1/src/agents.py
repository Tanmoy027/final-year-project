"""
Phase 3 — Multi-Agent Pipeline (LangGraph).

Orchestrates: Query Classifier → Retrieval → Citation Verification →
Legal Reasoning → Post-Reasoning Citation Check.

Uses Google Gemini for classification and reasoning. All intermediate
outputs stay in the LangGraph state so every step is inspectable.
"""

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, TypedDict

from google import genai
from langgraph.graph import END, StateGraph

from src.config import GEMINI_API_KEY, GEMINI_MODEL, RETRIEVAL_TOP_K, INDEX_DIR
from src.corpus import Document, format_citation, load_corpus
from src.memory import SessionManager
from src.retrieval import HybridRetriever, detect_language

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Module-level retriever cache (expensive to build, so reuse)
# ═══════════════════════════════════════════════════════════════════════════════

_retriever_cache: Optional[HybridRetriever] = None


def get_retriever() -> HybridRetriever:
    """Return the cached HybridRetriever, building or loading indexes as needed."""
    global _retriever_cache
    if _retriever_cache is not None:
        return _retriever_cache

    logger.info("Initializing HybridRetriever …")
    corpus = load_corpus()
    retriever = HybridRetriever(corpus)

    # Try to load pre-built indexes
    if (INDEX_DIR / "documents.pkl").exists():
        logger.info("Loading pre-built indexes from %s", INDEX_DIR)
        retriever.load_indexes(INDEX_DIR)
    else:
        logger.info("Building indexes (first run) …")
        retriever.build_indexes(batch_size=32)
        retriever.save_indexes(INDEX_DIR)

    _retriever_cache = retriever
    return retriever


_gemini_client: Optional[genai.Client] = None

def _get_gemini_client() -> genai.Client:
    """Configure Gemini client, raising a clear error if the key is missing."""
    global _gemini_client
    if _gemini_client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. "
                "Set it in your .env file or as an environment variable."
            )
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


# ═══════════════════════════════════════════════════════════════════════════════
# LangGraph State
# ═══════════════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    query: str
    detected_language: str
    query_type: str                     # definitional | procedural | comparative | penalty | out_of_scope
    retrieved_docs: List[dict]          # serialised Document dicts
    verified_docs: List[dict]
    answer: str
    citations: List[str]
    conversation_history: List[dict]    # [{role, content}]
    session_id: str
    error: Optional[str]


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline Nodes
# ═══════════════════════════════════════════════════════════════════════════════

def classify_query(state: AgentState) -> AgentState:
    """
    Node 1 – Query Classifier.

    Detects the query language and classifies its legal intent using Gemini.
    Falls back to local language detection if the API call fails.
    """
    logger.info("Classifying query …")
    query = state["query"]

    # Quick local language detection as fallback baseline
    local_lang = detect_language(query)

    try:
        client = _get_gemini_client()
        prompt = (
            "Analyze the following query related to Bangladeshi law.\n\n"
            f'Query: "{query}"\n\n'
            "Tasks:\n"
            "1. Detect the language: 'en' for English, 'bn' for Bangla.\n"
            "2. Classify the intent into EXACTLY one of: "
            "'definitional', 'procedural', 'comparative', 'penalty', 'out_of_scope'.\n"
            "   - 'out_of_scope' = not about Bangladeshi law at all.\n\n"
            "Return ONLY a JSON object: "
            '{"detected_language": "...", "query_type": "..."}\n'
            "No other text."
        )
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )
        text = response.text.strip()

        # Strip markdown fences if present
        if "```" in text:
            text = re.sub(r"```(?:json)?", "", text).strip()

        result = json.loads(text)
        state["detected_language"] = result.get("detected_language", local_lang)
        state["query_type"] = result.get("query_type", "definitional")

    except json.JSONDecodeError as e:
        logger.warning("Failed to parse classifier JSON (%s); using local detection", e)
        state["detected_language"] = local_lang
        state["query_type"] = "definitional"
    except Exception as e:
        logger.error("Classification failed: %s", e)
        state["detected_language"] = local_lang
        state["query_type"] = "definitional"

    logger.info(
        "Classified → language=%s, type=%s",
        state["detected_language"],
        state["query_type"],
    )
    return state


def route_query(state: AgentState) -> str:
    """Conditional edge: route to retrieval or out-of-scope handler."""
    return "out_of_scope" if state.get("query_type") == "out_of_scope" else "retrieve"


def retrieve_documents(state: AgentState) -> AgentState:
    """
    Node 2 – Retrieval.

    Calls the hybrid retriever and serialises Document objects for the state.
    """
    logger.info("Retrieving documents …")
    retriever = get_retriever()
    docs = retriever.retrieve(state["query"], k=RETRIEVAL_TOP_K)

    serialised = []
    for doc in docs:
        serialised.append(asdict(doc))

    state["retrieved_docs"] = serialised
    logger.info("Retrieved %d documents", len(serialised))
    return state


def verify_citations(state: AgentState) -> AgentState:
    """
    Node 3 – Citation Verification (pre-reasoning).

    Passes retrieved docs through as verified.  The real verification
    happens in ``post_verify_citations`` after the reasoning node.
    """
    logger.info("Pre-verifying citations (pass-through) …")
    state["verified_docs"] = list(state.get("retrieved_docs", []))
    return state


def legal_reasoning(state: AgentState) -> AgentState:
    """
    Node 4 – Legal Reasoning.

    Uses Gemini to synthesise a plain-language answer grounded ONLY in
    the verified documents, with bilingual citations.
    """
    logger.info("Generating legal reasoning …")

    # Build context from verified docs
    context_parts = []
    for i, doc in enumerate(state.get("verified_docs", []), start=1):
        context_parts.append(
            f"--- Document {i} ---\n"
            f"Act: {doc.get('law_name_en', '')} / {doc.get('law_name_bn', '')}\n"
            f"Section: {doc.get('section_no_en', '')} ({doc.get('section_name_en', '')}) "
            f"/ {doc.get('section_no_bn', '')} ({doc.get('section_name_bn', '')})\n"
            f"Text: {doc.get('text', '')}\n"
        )
    context = "\n".join(context_parts)

    # Conversation history
    history = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content']}"
        for msg in state.get("conversation_history", [])
    )

    lang = state.get("detected_language", "en")
    lang_name = "Bangla (বাংলা)" if lang == "bn" else "English"

    system_prompt = (
        "You are an Explainable Legal AI Assistant for Bangladeshi Law.\n\n"
        "RULES:\n"
        "1. Answer ONLY from the verified documents provided below.\n"
        f"2. Write your answer in {lang_name}.\n"
        "3. For every legal claim, cite the exact section in BOTH languages, "
        "e.g. \"Section 302/ধারা ৩০২, The Penal Code, 1860/দণ্ডবিধি, ১৮৬০\".\n"
        "4. NEVER fabricate or infer sections not present in the documents.\n"
        "5. If the answer cannot be found in the provided documents, say so "
        "explicitly.\n"
        "6. Keep the answer clear and well-structured."
    )

    user_prompt = (
        f"Conversation history:\n{history}\n\n"
        f"Verified documents:\n{context}\n\n"
        f"User query: {state['query']}"
    )

    try:
        client = _get_gemini_client()
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user_prompt,
            config=genai.types.GenerateContentConfig(
                system_instruction=system_prompt,
            )
        )
        state["answer"] = response.text
    except Exception as e:
        logger.error("Reasoning failed: %s", e)
        state["answer"] = (
            "I encountered an error while generating the legal analysis. "
            "Please try again."
        )
        state["error"] = str(e)

    return state


def post_verify_citations(state: AgentState) -> AgentState:
    """
    Node 5 – Post-Reasoning Citation Check (no LLM).

    Extracts section references from the answer and verifies each one
    exists in the verified documents.  Unverified citations are flagged.
    """
    logger.info("Post-verifying citations …")
    answer = state.get("answer", "")
    verified_docs = state.get("verified_docs", [])

    # Build set of valid section numbers from verified docs
    valid_sections = set()
    for doc in verified_docs:
        sec = doc.get("section_no_en", "")
        if sec:
            valid_sections.add(sec)

    # Extract section references from the answer
    # Patterns: "Section 302", "section 302", "ধারা ৩০২", etc.
    en_pattern = re.findall(r"[Ss]ection\s+(\d+[A-Za-z]?)", answer)
    bn_digits_map = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    bn_pattern = re.findall(r"ধারা\s+([\u09E6-\u09EF]+[ক-হ]?)", answer)
    bn_converted = [p.translate(bn_digits_map) for p in bn_pattern]

    all_cited = set(en_pattern) | set(bn_converted)

    verified_citations = []
    unverified = []
    for sec in all_cited:
        if sec in valid_sections:
            verified_citations.append(sec)
        else:
            unverified.append(sec)

    if unverified:
        logger.warning(
            "Unsupported citations found in answer: %s. "
            "These are NOT backed by retrieved documents.",
            unverified,
        )

    state["citations"] = sorted(verified_citations)
    return state


def out_of_scope_handler(state: AgentState) -> AgentState:
    """Handle out-of-scope queries with a polite redirect."""
    logger.info("Handling out-of-scope query …")
    if state.get("detected_language") == "bn":
        state["answer"] = (
            "দুঃখিত, আপনার প্রশ্নটি বাংলাদেশের আইনের আওতার বাইরে। "
            "আমি শুধুমাত্র বাংলাদেশের দণ্ডবিধি, ফৌজদারি কার্যবিধি, শ্রম আইন, "
            "আইসিটি আইন, কোম্পানি আইন এবং দেওয়ানি কার্যবিধি সম্পর্কিত "
            "প্রশ্নের উত্তর দিতে পারি।"
        )
    else:
        state["answer"] = (
            "I'm sorry, your question falls outside the scope of Bangladeshi law. "
            "I can assist with questions about the Penal Code, Criminal Procedure Code, "
            "Labour Act, ICT Act, Companies Act, and Civil Procedure Code of Bangladesh."
        )
    state["citations"] = []
    state["retrieved_docs"] = []
    state["verified_docs"] = []
    return state


# ═══════════════════════════════════════════════════════════════════════════════
# Graph Construction
# ═══════════════════════════════════════════════════════════════════════════════

def build_pipeline():
    """
    Build and compile the LangGraph pipeline.

    Graph topology::

        ┌─────────┐     ┌──────────┐     ┌────────┐     ┌───────────┐     ┌─────────────┐
        │classify │──▸──│ retrieve │──▸──│ verify │──▸──│ reasoning │──▸──│ post_verify │──▸ END
        └────┬────┘     └──────────┘     └────────┘     └───────────┘     └─────────────┘
             │
             └──── (out_of_scope) ──▸──┌──────────────┐
                                       │ out_of_scope │──▸ END
                                       └──────────────┘
    """
    workflow = StateGraph(AgentState)

    # Nodes
    workflow.add_node("classify", classify_query)
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("verify", verify_citations)
    workflow.add_node("reasoning", legal_reasoning)
    workflow.add_node("post_verify", post_verify_citations)
    workflow.add_node("out_of_scope", out_of_scope_handler)

    # Entry point
    workflow.set_entry_point("classify")

    # Conditional routing after classification
    workflow.add_conditional_edges(
        "classify",
        route_query,
        {"retrieve": "retrieve", "out_of_scope": "out_of_scope"},
    )

    # Linear pipeline after retrieval
    workflow.add_edge("retrieve", "verify")
    workflow.add_edge("verify", "reasoning")
    workflow.add_edge("reasoning", "post_verify")
    workflow.add_edge("post_verify", END)
    workflow.add_edge("out_of_scope", END)

    return workflow.compile()


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience function
# ═══════════════════════════════════════════════════════════════════════════════

def ask(
    query: str,
    session_id: str = "default",
    retriever: Optional[HybridRetriever] = None,
) -> dict:
    """
    Run a single query through the full pipeline.

    Parameters
    ----------
    query : str
        The user's question.
    session_id : str
        Session identifier for memory management.
    retriever : HybridRetriever, optional
        Pre-built retriever.  If provided, it replaces the module cache.

    Returns
    -------
    dict
        The final ``AgentState`` with answer, citations, and all
        intermediate outputs.
    """
    global _retriever_cache
    if retriever is not None:
        _retriever_cache = retriever

    # Load conversation history
    session = SessionManager(session_id)
    history_text = session.get_context_for_llm()
    history_list = []
    for turn in session.get_recent_turns():
        history_list.append({"role": turn.role, "content": turn.content})

    # Initial state
    initial_state: AgentState = {
        "query": query,
        "detected_language": "en",
        "query_type": "",
        "retrieved_docs": [],
        "verified_docs": [],
        "answer": "",
        "citations": [],
        "conversation_history": history_list,
        "session_id": session_id,
        "error": None,
    }

    # Run the pipeline
    graph = build_pipeline()
    final_state = graph.invoke(initial_state)

    # Persist the turn
    session.add_turn("user", query)
    session.add_turn(
        "assistant",
        final_state.get("answer", ""),
        metadata={
            "citations": final_state.get("citations", []),
            "query_type": final_state.get("query_type", ""),
        },
    )
    session.summarize_if_needed()

    return dict(final_state)
