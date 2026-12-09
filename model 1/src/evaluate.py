"""
Phase 5 — Evaluation Harness.

Measures retrieval precision/recall, citation correctness, and
hallucination rates.  Compares the full RAG pipeline against a
no-retrieval baseline when an API key is available.
"""

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

from tabulate import tabulate

from src.config import GEMINI_API_KEY, GEMINI_MODEL, RETRIEVAL_TOP_K
from src.corpus import Document, format_citation, load_corpus
from src.retrieval import HybridRetriever

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Data classes
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class TestCase:
    question: str
    language: str                   # 'en' or 'bn'
    expected_act: str               # e.g. 'The Penal Code, 1860'
    expected_sections: List[str]    # e.g. ['300', '301']
    query_type: str                 # definitional | procedural | penalty
    description: str                # human-readable label


@dataclass
class EvaluationResult:
    test_case: TestCase
    retrieved_sections: List[str]
    precision_at_k: float
    recall_at_k: float
    citation_correct: bool
    hallucination_detected: bool
    rag_answer: str
    baseline_answer: str
    notes: str


# ═══════════════════════════════════════════════════════════════════════════════
# Built-in test set (20 cases covering all 6 acts)
# ═══════════════════════════════════════════════════════════════════════════════

TEST_CASES = [
    # ── Penal Code ─────────────────────────────────────────────────────────
    TestCase("What is the definition of murder?", "en",
             "The Penal Code, 1860", ["300"], "definitional", "Murder definition"),
    TestCase("What is the punishment for murder?", "en",
             "The Penal Code, 1860", ["302"], "penalty", "Murder punishment"),
    TestCase("What constitutes theft?", "en",
             "The Penal Code, 1860", ["378"], "definitional", "Theft definition"),
    TestCase("What is the punishment for robbery?", "en",
             "The Penal Code, 1860", ["392", "393", "394"], "penalty", "Robbery punishment"),

    # ── CrPC ───────────────────────────────────────────────────────────────
    TestCase("How is bail granted in non-bailable offences?", "en",
             "The Code of Criminal Procedure, 1898", ["497"], "procedural", "Bail procedure"),
    TestCase("What is the procedure for arrest without warrant?", "en",
             "The Code of Criminal Procedure, 1898", ["54", "55"], "procedural", "Arrest without warrant"),
    TestCase("What is FIR?", "en",
             "The Code of Criminal Procedure, 1898", ["154"], "definitional", "FIR definition"),

    # ── ICT Act ────────────────────────────────────────────────────────────
    TestCase("What constitutes hacking under ICT Act?", "en",
             "Information and Communication Technology Act, 2006", ["56"], "definitional", "Hacking definition"),
    TestCase("What is the punishment for cybercrime?", "en",
             "Information and Communication Technology Act, 2006", ["56", "57"], "penalty", "Cybercrime punishment"),

    # ── Labour Act ─────────────────────────────────────────────────────────
    TestCase("What are the working hours for workers?", "en",
             "Bangladesh Labour Act, 2006", ["100", "101", "102"], "definitional", "Working hours"),
    TestCase("What are the rules about maternity benefit?", "en",
             "Bangladesh Labour Act, 2006", ["45", "46", "47"], "procedural", "Maternity benefit"),

    # ── Companies Act ──────────────────────────────────────────────────────
    TestCase("How is a company incorporated?", "en",
             "The Companies Act, 1994", ["5", "6", "7"], "procedural", "Company incorporation"),
    TestCase("What is the definition of a prospectus?", "en",
             "The Companies Act, 1994", ["135"], "definitional", "Prospectus definition"),

    # ── Civil Procedure ────────────────────────────────────────────────────
    TestCase("What is the procedure for filing a civil suit?", "en",
             "The Code of Civil Procedure, 1908", ["26"], "procedural", "Filing civil suit"),

    # ── Bangla queries ─────────────────────────────────────────────────────
    TestCase("খুনের সংজ্ঞা কী?", "bn",
             "The Penal Code, 1860", ["300"], "definitional", "Murder definition (BN)"),
    TestCase("চুরির শাস্তি কত?", "bn",
             "The Penal Code, 1860", ["379"], "penalty", "Theft punishment (BN)"),
    TestCase("জামিন কিভাবে পাওয়া যায়?", "bn",
             "The Code of Criminal Procedure, 1898", ["496", "497"], "procedural", "Bail procedure (BN)"),
    TestCase("শ্রমিকদের মজুরি কত?", "bn",
             "Bangladesh Labour Act, 2006", ["120", "121"], "definitional", "Worker wages (BN)"),
    TestCase("সাইবার অপরাধের শাস্তি কত?", "bn",
             "Information and Communication Technology Act, 2006", ["56", "57"], "penalty", "Cybercrime punishment (BN)"),
    TestCase("কোম্পানি কিভাবে নিবন্ধন করতে হয়?", "bn",
             "The Companies Act, 1994", ["5", "6"], "procedural", "Company registration (BN)"),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════════

_BN_TO_EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def _normalise_section(sec: str) -> str:
    """Normalise a section number to English digits."""
    return sec.strip().translate(_BN_TO_EN)


def precision_at_k(retrieved: List[str], expected: List[str], k: int) -> float:
    """Fraction of top-k retrieved sections that are relevant."""
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = set(top) & set(expected)
    return len(hits) / len(top)


def recall_at_k(retrieved: List[str], expected: List[str], k: int) -> float:
    """Fraction of expected sections found in top-k."""
    if not expected:
        return 0.0
    top = set(retrieved[:k])
    hits = top & set(expected)
    return len(hits) / len(expected)


def _extract_sections_from_text(text: str) -> List[str]:
    """Extract section numbers from answer text."""
    pattern = r"(?:Section|Sec\.?|ধারা)\s*([0-9০-৯]+[A-Za-zক-হ]?)"
    matches = re.findall(pattern, text, re.IGNORECASE)
    return [_normalise_section(m) for m in matches]


def check_citation_correctness(
    answer: str, verified_section_nos: List[str]
) -> bool:
    """All cited sections in the answer must exist in verified docs."""
    cited = _extract_sections_from_text(answer)
    if not cited:
        return True  # vacuously true
    valid = set(verified_section_nos)
    return all(c in valid for c in cited)


def check_hallucination(
    answer: str, verified_section_nos: List[str]
) -> bool:
    """True if the answer cites sections NOT in verified docs."""
    return not check_citation_correctness(answer, verified_section_nos)


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_evaluation(
    retriever: HybridRetriever,
    test_cases: Optional[List[TestCase]] = None,
    k: int = RETRIEVAL_TOP_K,
    run_baseline: bool = True,
) -> List[EvaluationResult]:
    """
    Run the full evaluation harness.

    * Retrieval metrics (precision/recall@k) always run.
    * LLM-based RAG vs baseline comparison runs only when
      ``GEMINI_API_KEY`` is set and ``run_baseline`` is True.
    """
    if test_cases is None:
        test_cases = TEST_CASES

    can_run_llm = bool(GEMINI_API_KEY) and run_baseline
    _gemini_client = None
    
    if can_run_llm:
        try:
            from google import genai
            from src.agents import ask as rag_ask
            _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        except Exception as e:
            logger.warning("LLM evaluation disabled: %s", e)
            can_run_llm = False

    results: List[EvaluationResult] = []

    for tc in test_cases:
        logger.info("Evaluating: %s", tc.description)

        # ── 1. Retrieval ──────────────────────────────────────────────────
        try:
            retrieved_docs = retriever.retrieve(tc.question, k=k)
        except Exception as e:
            logger.error("Retrieval failed for '%s': %s", tc.question, e)
            retrieved_docs = []

        # Extract section numbers from retrieved docs that match the expected act
        retrieved_sections: List[str] = []
        all_retrieved_sections: List[str] = []
        for doc in retrieved_docs:
            sec = _normalise_section(doc.section_no_en)
            all_retrieved_sections.append(sec)
            if doc.law_name_en.strip().lower() == tc.expected_act.strip().lower():
                retrieved_sections.append(sec)

        p = precision_at_k(retrieved_sections, tc.expected_sections, k)
        r = recall_at_k(retrieved_sections, tc.expected_sections, k)

        # ── 2. LLM evaluation (optional) ─────────────────────────────────
        rag_ans = ""
        baseline_ans = ""
        cit_correct = False
        hallucinated = False
        notes = ""

        if can_run_llm and _gemini_client:
            try:
                # RAG pipeline
                state = rag_ask(tc.question, session_id=f"eval_{id(tc)}", retriever=retriever)
                rag_ans = state.get("answer", "")

                # Baseline (raw Gemini, no retrieval)
                resp = _gemini_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents="Answer the following question about Bangladeshi law. "
                             f"Question: {tc.question}"
                )
                baseline_ans = resp.text

                cit_correct = check_citation_correctness(rag_ans, all_retrieved_sections)
                hallucinated = check_hallucination(rag_ans, all_retrieved_sections)
            except Exception as e:
                notes = f"LLM evaluation failed: {e}"
                logger.warning(notes)
        else:
            notes = "LLM evaluation skipped (no API key)"

        results.append(EvaluationResult(
            test_case=tc,
            retrieved_sections=retrieved_sections,
            precision_at_k=p,
            recall_at_k=r,
            citation_correct=cit_correct,
            hallucination_detected=hallucinated,
            rag_answer=rag_ans,
            baseline_answer=baseline_ans,
            notes=notes,
        ))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Report
# ═══════════════════════════════════════════════════════════════════════════════

def generate_report(results: List[EvaluationResult]) -> str:
    """Generate a formatted evaluation report."""
    if not results:
        return "No results to report."

    n = len(results)
    avg_p = sum(r.precision_at_k for r in results) / n
    avg_r = sum(r.recall_at_k for r in results) / n
    llm_ran = any(r.rag_answer for r in results)

    lines = [
        "",
        "=" * 70,
        "  LEGAL AI ASSISTANT — EVALUATION REPORT",
        "=" * 70,
        f"  Total test cases:       {n}",
        f"  Average Precision@k:    {avg_p:.4f}",
        f"  Average Recall@k:       {avg_r:.4f}",
    ]

    if llm_ran:
        cc = sum(1 for r in results if r.citation_correct)
        hc = sum(1 for r in results if r.hallucination_detected)
        lines.append(f"  Citation correctness:   {cc}/{n} ({cc / n:.1%})")
        lines.append(f"  Hallucinations:         {hc}/{n} ({hc / n:.1%})")

    lines.append("")
    lines.append("  PER-QUERY RESULTS")
    lines.append("  " + "-" * 66)

    # Build table
    rows = []
    for r in results:
        row = [
            r.test_case.description,
            r.test_case.query_type,
            r.test_case.language.upper(),
            f"{r.precision_at_k:.2f}",
            f"{r.recall_at_k:.2f}",
            ", ".join(r.retrieved_sections[:5]) or "—",
        ]
        if llm_ran:
            row.extend([
                "✓" if r.citation_correct else "✗",
                "⚠" if r.hallucination_detected else "—",
            ])
        rows.append(row)

    headers = ["Description", "Type", "Lang", "P@k", "R@k", "Retrieved §§"]
    if llm_ran:
        headers.extend(["Cit.", "Hall."])

    lines.append(tabulate(rows, headers=headers, tablefmt="grid"))
    lines.append("")
    return "\n".join(lines)


def save_results(results: List[EvaluationResult], path: Path) -> None:
    """Save evaluation results to a JSON file."""
    data = []
    for r in results:
        entry = {
            "description": r.test_case.description,
            "question": r.test_case.question,
            "language": r.test_case.language,
            "expected_act": r.test_case.expected_act,
            "expected_sections": r.test_case.expected_sections,
            "retrieved_sections": r.retrieved_sections,
            "precision_at_k": r.precision_at_k,
            "recall_at_k": r.recall_at_k,
            "citation_correct": r.citation_correct,
            "hallucination_detected": r.hallucination_detected,
            "rag_answer": r.rag_answer[:500] if r.rag_answer else "",
            "baseline_answer": r.baseline_answer[:500] if r.baseline_answer else "",
            "notes": r.notes,
        }
        data.append(entry)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info("Evaluation results saved to %s", path)
