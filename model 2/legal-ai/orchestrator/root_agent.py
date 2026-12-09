import os
import re
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))

from agents.citation_verifier import verify_citations
from core.evidence_ledger import EvidenceLedger
from core.language_detector import detect_language
from core.llm_client import chat, get_model
from core.prompts import (
    ADVOCATE_A_SYSTEM_PROMPT,
    ADVOCATE_B_SYSTEM_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    build_advocate_user_prompt,
    build_judge_user_prompt,
)
from tools.hybrid_retriever import hybrid_retrieve

# Optional Google ADK graph (kept for the architecture description in the thesis).
# The API uses run_pipeline() below, which does not depend on ADK.
try:
    from google.adk.agents import SequentialAgent, ParallelAgent
    from agents.retrieval_agent import retrieval_agent
    from agents.advocate_a import advocate_a
    from agents.advocate_b import advocate_b
    from agents.judge_agent import judge_agent

    advocate_parallel = ParallelAgent(
        name="AdvocatePanel",
        sub_agents=[advocate_a, advocate_b]
    )

    orchestrator = SequentialAgent(
        name="LegalAI_Orchestrator",
        sub_agents=[
            retrieval_agent,
            advocate_parallel,
            judge_agent,
        ]
    )
except Exception as _adk_err:  # ADK missing or incompatible: pipeline still works
    orchestrator = None


def _run_advocate(role: str, system_prompt: str, user_prompt: str) -> str:
    try:
        return chat(role, user_prompt, system_prompt=system_prompt,
                    temperature=0.3, max_tokens=6000)
    except Exception as e:
        return (f"INTERPRETATION: This advocate could not respond "
                f"({get_model(role)} error: {e}).\nCONFIDENCE: LOW — model call failed.")


def run_pipeline(query: str, session_id: str = None) -> dict:
    """Run the full System B pipeline: retrieve -> 2 advocates -> judge -> verify."""

    # Step 1: Language Detection
    lang = detect_language(query)

    # Step 2: Retrieval
    results = hybrid_retrieve(query, lang=lang, top_k=8)
    ledger = EvidenceLedger()
    ledger.populate(results)
    evidence_context = ledger.get_context_for_agents()

    if not results:
        return {
            'answer': 'No relevant legal sections found for your query.',
            'citations': [],
            'interpretation': 'N/A',
            'confidence': 'LOW',
            'dropped_citations': [],
            'flagged_machine_translated': [],
            'language_detected': lang
        }

    # Steps 3 + 4: Advocate A and Advocate B run in parallel
    advocate_prompt = build_advocate_user_prompt(query, evidence_context)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(_run_advocate, "advocate_a", ADVOCATE_A_SYSTEM_PROMPT, advocate_prompt)
        fut_b = pool.submit(_run_advocate, "advocate_b", ADVOCATE_B_SYSTEM_PROMPT, advocate_prompt)
        advocate_a_output = fut_a.result()
        advocate_b_output = fut_b.result()

    # Step 5: Judge
    judge_prompt = build_judge_user_prompt(query, evidence_context,
                                           advocate_a_output, advocate_b_output)
    judge_output = chat("judge", judge_prompt, system_prompt=JUDGE_SYSTEM_PROMPT,
                        temperature=0.2, max_tokens=8000)

    # Step 6: Citation Verification
    verified = verify_citations(judge_output, ledger)

    # Parse interpretation and confidence from judge output
    interpretation = 'COMBINED'
    confidence = 'MEDIUM'
    interp_match = re.search(r'INTERPRETATION ADOPTED:\s*\**\s*(\w+)', judge_output)
    if interp_match:
        interpretation = interp_match.group(1).upper()
    conf_match = re.search(r'CONFIDENCE:\s*\**\s*(HIGH|MEDIUM|LOW)', judge_output, re.IGNORECASE)
    if conf_match:
        confidence = conf_match.group(1).upper()

    return {
        'answer': verified['final_answer'],
        'citations': verified['verified_citations'],
        'interpretation': interpretation,
        'confidence': confidence,
        'dropped_citations': verified['dropped_citations'],
        'flagged_machine_translated': verified['flagged_citations'],
        'language_detected': lang,
        'citation_score': verified['citation_score'],
        'advocate_a_output': advocate_a_output,
        'advocate_b_output': advocate_b_output
    }
