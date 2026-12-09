"""
Comprehensive RAG Evaluation Suite for Bangladesh Legal AI
Computes all standard metrics for academic paper reporting.

Metrics:
  1. Retrieval: Recall@K, Precision@K, MRR
  2. Generation: Faithfulness, Answer Relevance (LLM-judge), Citation Accuracy
  3. Hallucination Rate (with baseline comparison)
  4. End-to-End QA: SQuAD EM & F1, ROUGE-1/2/L, BERTScore
  5. Cross-Act Retrieval
"""

import json, os, sys, re, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))

from core.llm_client import chat
from tools.hybrid_retriever import hybrid_retrieve
from core.language_detector import detect_language
from core.evidence_ledger import EvidenceLedger
from agents.citation_verifier import verify_citations
from orchestrator.root_agent import run_pipeline
from tools.section_lookup import section_exists

# HuggingFace evaluate metrics
from evaluate import load as load_metric

print("Loading HuggingFace metrics...")
squad_metric = load_metric("squad")
rouge_metric = load_metric("rouge")
bertscore_metric = load_metric("bertscore")
print("Metrics loaded.\n")


# ── API Clients ──────────────────────────────────────────────

def call_nvidia(prompt, max_tokens=2048):
    """LLM helper used by the evaluator (now the tokens.bd judge model)."""
    return chat("judge", prompt, temperature=0.3, max_tokens=max_tokens)


# ── Load Test Questions ──────────────────────────────────────
def load_test_questions(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_questions.json')
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ── Build Reference Answers from Dataset ─────────────────────
def build_reference_answer(expected_sections):
    """Build a reference answer from the actual law text in the dataset."""
    if not expected_sections:
        return "This question is ambiguous and cannot be answered with the available legal provisions."

    from tools.section_lookup import get_section_info
    parts = []
    for section_id in expected_sections:
        info = get_section_info(section_id)
        if info:
            law = info.get('law_name_en', '')
            sec = info.get('section_no_en', '')
            name = info.get('section_name_en', '')
            content = info.get('content_en', '')
            parts.append(f"Section {sec} ({name}) of {law}: {content[:300]}")
        else:
            parts.append(f"Section {section_id} is referenced.")
    return " ".join(parts) if parts else "No reference answer available."


# ═══════════════════════════════════════════════════════════════
# 1. RETRIEVAL METRICS: Recall@K, Precision@K, MRR
# ═══════════════════════════════════════════════════════════════

def compute_retrieval_metrics(questions, k_values=[3, 5, 10]):
    """Compute Recall@K, Precision@K, and MRR for the hybrid retriever."""
    print("\n" + "=" * 60)
    print("1. RETRIEVAL METRICS")
    print("=" * 60)

    metrics = {k: {'recall': [], 'precision': []} for k in k_values}
    reciprocal_ranks = []

    for i, q in enumerate(questions):
        expected = set(q.get('expected_sections', []))
        if not expected:
            continue

        query = q.get('question_bn', q['question_en']) if q.get('type') == 'bangla' else q['question_en']
        lang = detect_language(query)

        max_k = max(k_values)
        results = hybrid_retrieve(query, lang=lang, top_k=max_k)
        retrieved_ids = [r.get('node_id', '') for r in results]

        # MRR
        first_rank = None
        for rank, rid in enumerate(retrieved_ids, 1):
            if rid in expected:
                first_rank = rank
                break
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)

        # Recall@K and Precision@K
        for k in k_values:
            top_k_ids = set(retrieved_ids[:k])
            relevant_in_k = top_k_ids & expected
            recall = len(relevant_in_k) / len(expected) if expected else 0
            precision = len(relevant_in_k) / k
            metrics[k]['recall'].append(recall)
            metrics[k]['precision'].append(precision)

        print(f"  [{i+1}] {q['id']}: Retrieved {len(retrieved_ids)} | "
              f"Expected {len(expected)} | RR={reciprocal_ranks[-1]:.3f}")

    result = {}
    for k in k_values:
        avg_recall = sum(metrics[k]['recall']) / len(metrics[k]['recall']) if metrics[k]['recall'] else 0
        avg_precision = sum(metrics[k]['precision']) / len(metrics[k]['precision']) if metrics[k]['precision'] else 0
        result[f'recall@{k}'] = avg_recall
        result[f'precision@{k}'] = avg_precision
        print(f"\n  Recall@{k}:    {avg_recall:.4f}")
        print(f"  Precision@{k}: {avg_precision:.4f}")

    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0
    result['mrr'] = mrr
    print(f"\n  MRR: {mrr:.4f}")

    return result


# ═══════════════════════════════════════════════════════════════
# 2. GENERATION METRICS: Faithfulness, Answer Relevance
# ═══════════════════════════════════════════════════════════════

def compute_faithfulness(answer, evidence_context):
    """Use LLM to judge if each claim is supported by the evidence ledger."""
    prompt = f"""You are evaluating FAITHFULNESS of a legal AI answer.

EVIDENCE LEDGER (the only valid source of truth):
{evidence_context[:3000]}

ANSWER TO EVALUATE:
{answer[:1500]}

TASK: Count how many claims in the answer are SUPPORTED vs UNSUPPORTED by the Evidence Ledger.

Respond ONLY with a JSON object:
{{"supported": <number>, "unsupported": <number>, "total": <total claims>}}"""
    try:
        response = call_nvidia(prompt, max_tokens=200)
        json_match = re.search(r'\{[^}]+\}', response)
        if json_match:
            data = json.loads(json_match.group())
            supported = data.get('supported', 0)
            total = data.get('total', 1)
            return supported / total if total > 0 else 1.0
    except Exception as e:
        print(f"    Faithfulness eval error: {e}")
    return 0.0


def compute_answer_relevance(question, answer):
    """Use LLM-as-judge to score answer relevance 1-5."""
    prompt = f"""You are evaluating if a legal AI answer is RELEVANT to the user's question.

QUESTION: {question}
ANSWER: {answer[:1500]}

Score relevance on 1-5 scale:
  1=Completely irrelevant  2=Barely relevant  3=Partially relevant
  4=Mostly relevant  5=Fully relevant

Respond with ONLY a JSON object: {{"score": <1-5>}}"""
    try:
        response = call_nvidia(prompt, max_tokens=100)
        json_match = re.search(r'\{[^}]+\}', response)
        if json_match:
            data = json.loads(json_match.group())
            return data.get('score', 3)
    except Exception as e:
        print(f"    Relevance eval error: {e}")
    return 3


# ═══════════════════════════════════════════════════════════════
# 3. HuggingFace METRICS: SQuAD EM/F1, ROUGE, BERTScore
# ═══════════════════════════════════════════════════════════════

def compute_squad_metrics(predictions, references):
    """
    Compute SQuAD-style Exact Match and F1.
    predictions: list of {"id": str, "prediction_text": str}
    references:  list of {"id": str, "answers": {"text": [str], "answer_start": [int]}}
    """
    results = squad_metric.compute(predictions=predictions, references=references)
    return {
        'squad_exact_match': results['exact_match'],
        'squad_f1': results['f1']
    }


def compute_rouge_scores(predictions, references):
    """Compute ROUGE-1, ROUGE-2, ROUGE-L scores."""
    results = rouge_metric.compute(predictions=predictions, references=references)
    return {
        'rouge1': results['rouge1'],
        'rouge2': results['rouge2'],
        'rougeL': results['rougeL'],
        'rougeLsum': results['rougeLsum']
    }


def compute_bertscore(predictions, references):
    """Compute BERTScore (precision, recall, F1)."""
    results = bertscore_metric.compute(
        predictions=predictions,
        references=references,
        lang="en",
        model_type="distilbert-base-uncased"  # Lighter model, faster
    )
    return {
        'bertscore_precision': sum(results['precision']) / len(results['precision']),
        'bertscore_recall': sum(results['recall']) / len(results['recall']),
        'bertscore_f1': sum(results['f1']) / len(results['f1'])
    }


# ═══════════════════════════════════════════════════════════════
# 4. BASELINE SYSTEMS
# ═══════════════════════════════════════════════════════════════

def run_baseline_a_no_rag(query):
    """Baseline A: Plain LLM without RAG."""
    prompt = f"""You are a legal expert on Bangladesh law. Answer the following question.
If you cite any legal sections, use the format [SOURCE: LAW_SECTION].
Question: {query}"""
    try:
        answer = call_nvidia(prompt)
        return {'answer': answer, 'citations': re.findall(r'\b([A-Z]+_[\w]+)\b', answer)}
    except Exception as e:
        return {'answer': f'Error: {e}', 'citations': []}


def run_baseline_b_single_agent(query):
    """Baseline B: Single-agent RAG — retrieval + one LLM, no adversarial debate."""
    lang = detect_language(query)
    results = hybrid_retrieve(query, lang=lang, top_k=8)
    ledger = EvidenceLedger()
    ledger.populate(results)
    evidence_context = ledger.get_context_for_agents()

    if not results:
        return {'answer': 'No relevant sections found.', 'citations': [], 'dropped': [], 'ledger': ledger}

    prompt = f"""You are a legal AI assistant for Bangladesh law.
Answer the following question using ONLY the evidence provided below.
Cite sections using [SOURCE: node_id] format.

EVIDENCE LEDGER:
{evidence_context}

QUESTION: {query}

Provide your answer with proper citations."""
    try:
        answer = call_nvidia(prompt)
        verified = verify_citations(answer, ledger)
        return {
            'answer': answer,
            'citations': verified['verified_citations'],
            'dropped': verified['dropped_citations'],
            'ledger': ledger
        }
    except Exception as e:
        return {'answer': f'Error: {e}', 'citations': [], 'dropped': [], 'ledger': ledger}


# ═══════════════════════════════════════════════════════════════
# MAIN EVALUATION RUNNER
# ═══════════════════════════════════════════════════════════════

def run_full_evaluation():
    questions = load_test_questions()
    print(f"\n{'='*70}")
    print(f"  BANGLADESH LEGAL AI — FULL EVALUATION SUITE")
    print(f"  Testing {len(questions)} questions across 3 systems")
    print(f"  Metrics: Retrieval + Generation + SQuAD + ROUGE + BERTScore")
    print(f"{'='*70}")

    # ── Phase 1: Retrieval Metrics ───────────────────────────
    retrieval_metrics = compute_retrieval_metrics(questions)

    # ── Phase 2: Run all 3 systems + collect for HF metrics ──
    print("\n" + "=" * 60)
    print("2-5. RUNNING ALL THREE SYSTEMS + COMPUTING METRICS")
    print("=" * 60)

    all_results = []

    # Collectors for HuggingFace batch metrics
    your_squad_preds, your_squad_refs = [], []
    base_a_squad_preds, base_a_squad_refs = [], []
    base_b_squad_preds, base_b_squad_refs = [], []
    your_rouge_preds, your_rouge_refs = [], []
    base_a_rouge_preds, base_a_rouge_refs = [], []
    base_b_rouge_preds, base_b_rouge_refs = [], []

    for i, q in enumerate(questions):
        query = q.get('question_bn', q['question_en']) if q.get('type') == 'bangla' else q['question_en']
        expected = set(q.get('expected_sections', []))
        qid = q['id']

        # Build reference answer from actual law text
        reference_answer = build_reference_answer(list(expected))

        print(f"\n[{i+1}/{len(questions)}] {qid}: {query[:60]}...")

        # ── Your Adversarial Multi-Agent System ──────────────
        print("  → Your System (Adversarial Multi-Agent)...")
        try:
            your_result = run_pipeline(query)
            your_answer = your_result.get('answer', '')
            your_citations = set(your_result.get('citations', []))
            your_dropped = your_result.get('dropped_citations', [])
        except Exception as e:
            print(f"    ERROR: {e}")
            your_answer = f"Error: {e}"
            your_citations = set()
            your_dropped = []
        time.sleep(3)

        # ── Baseline A: No RAG ───────────────────────────────
        print("  → Baseline A (No RAG)...")
        try:
            baseline_a = run_baseline_a_no_rag(query)
            baseline_a_answer = baseline_a['answer']
            baseline_a_citations = set(baseline_a['citations'])
        except Exception as e:
            print(f"    ERROR: {e}")
            baseline_a_answer = f"Error: {e}"
            baseline_a_citations = set()
        time.sleep(3)

        # ── Baseline B: Single-Agent RAG ─────────────────────
        print("  → Baseline B (Single-Agent RAG)...")
        try:
            baseline_b = run_baseline_b_single_agent(query)
            baseline_b_answer = baseline_b['answer']
            baseline_b_citations = set(baseline_b.get('citations', []))
            baseline_b_dropped = baseline_b.get('dropped', [])
        except Exception as e:
            print(f"    ERROR: {e}")
            baseline_b_answer = f"Error: {e}"
            baseline_b_citations = set()
            baseline_b_dropped = []
        time.sleep(3)

        # ── Retrieval recall ─────────────────────────────────
        lang = detect_language(query)
        retrieved = hybrid_retrieve(query, lang=lang, top_k=8)
        retrieved_ids = set(r.get('node_id', '') for r in retrieved)
        recall = len(retrieved_ids & expected) / len(expected) if expected else 1.0

        # Build evidence for faithfulness
        ledger = EvidenceLedger()
        ledger.populate(retrieved)
        evidence_context = ledger.get_context_for_agents()

        # ── Faithfulness (Your System) ───────────────────────
        print("  → Faithfulness check...")
        faith_score = compute_faithfulness(your_answer, evidence_context)
        time.sleep(2)

        # ── Answer Relevance (Your System) ───────────────────
        print("  → Relevance check...")
        relevance_score = compute_answer_relevance(query, your_answer)
        time.sleep(2)

        # ── Citation Accuracy ────────────────────────────────
        your_all_cited = your_citations | set(your_dropped)
        your_cit_acc = len(your_citations) / len(your_all_cited) if your_all_cited else 1.0

        baseline_a_valid = set(c for c in baseline_a_citations if section_exists(c))
        baseline_a_cit_acc = len(baseline_a_valid) / len(baseline_a_citations) if baseline_a_citations else 0.0

        baseline_b_all_cited = baseline_b_citations | set(baseline_b_dropped)
        baseline_b_cit_acc = len(baseline_b_citations) / len(baseline_b_all_cited) if baseline_b_all_cited else 1.0

        # ── Hallucination ────────────────────────────────────
        your_hall = len(your_dropped) / len(your_all_cited) if your_all_cited else 0
        base_a_hall = len(baseline_a_citations - baseline_a_valid) / len(baseline_a_citations) if baseline_a_citations else 0
        base_b_hall = len(baseline_b_dropped) / len(baseline_b_all_cited) if baseline_b_all_cited else 0

        # ── Citation Precision/Recall vs expected ────────────
        your_cit_prec = len(your_citations & expected) / len(your_citations) if your_citations else 0
        your_cit_recall = len(your_citations & expected) / len(expected) if expected else 1.0

        # ── Collect for SQuAD batch computation ──────────────
        squad_ref = {"id": qid, "answers": {"text": [reference_answer], "answer_start": [0]}}

        your_squad_preds.append({"id": qid, "prediction_text": your_answer})
        your_squad_refs.append(squad_ref)
        base_a_squad_preds.append({"id": qid, "prediction_text": baseline_a_answer})
        base_a_squad_refs.append(squad_ref)
        base_b_squad_preds.append({"id": qid, "prediction_text": baseline_b_answer})
        base_b_squad_refs.append(squad_ref)

        # ── Collect for ROUGE / BERTScore batch ──────────────
        your_rouge_preds.append(your_answer)
        your_rouge_refs.append(reference_answer)
        base_a_rouge_preds.append(baseline_a_answer)
        base_a_rouge_refs.append(reference_answer)
        base_b_rouge_preds.append(baseline_b_answer)
        base_b_rouge_refs.append(reference_answer)

        result_entry = {
            'id': qid,
            'question': query,
            'type': q.get('type', 'unknown'),
            'expected_sections': list(expected),
            'reference_answer': reference_answer[:200],
            'recall': recall,
            # Your system
            'your_answer': your_answer[:300],
            'your_citations': list(your_citations),
            'your_dropped': your_dropped,
            'your_citation_accuracy': your_cit_acc,
            'your_hallucination': your_hall,
            'your_faithfulness': faith_score,
            'your_relevance': relevance_score,
            'citation_precision': your_cit_prec,
            'citation_recall': your_cit_recall,
            # Baseline A
            'baseline_a_answer': baseline_a_answer[:300],
            'baseline_a_citations': list(baseline_a_citations),
            'baseline_a_citation_accuracy': baseline_a_cit_acc,
            'baseline_a_hallucination': base_a_hall,
            # Baseline B
            'baseline_b_answer': baseline_b_answer[:300],
            'baseline_b_citations': list(baseline_b_citations),
            'baseline_b_dropped': baseline_b_dropped,
            'baseline_b_citation_accuracy': baseline_b_cit_acc,
            'baseline_b_hallucination': base_b_hall,
        }
        all_results.append(result_entry)

        print(f"  ✓ Your:  CitAcc={your_cit_acc:.2f} | Faith={faith_score:.2f} | Rel={relevance_score}/5 | Hall={your_hall:.2f}")
        print(f"  ✓ BaseA: CitAcc={baseline_a_cit_acc:.2f} | Hall={base_a_hall:.2f}")
        print(f"  ✓ BaseB: CitAcc={baseline_b_cit_acc:.2f} | Hall={base_b_hall:.2f}")

    # ═══════════════════════════════════════════════════════════
    # COMPUTE HUGGINGFACE BATCH METRICS
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("COMPUTING HUGGINGFACE METRICS (SQuAD / ROUGE / BERTScore)")
    print("=" * 60)

    # SQuAD EM & F1
    print("  Computing SQuAD EM & F1...")
    your_squad = compute_squad_metrics(your_squad_preds, your_squad_refs)
    base_a_squad = compute_squad_metrics(base_a_squad_preds, base_a_squad_refs)
    base_b_squad = compute_squad_metrics(base_b_squad_preds, base_b_squad_refs)

    # ROUGE
    print("  Computing ROUGE scores...")
    your_rouge = compute_rouge_scores(your_rouge_preds, your_rouge_refs)
    base_a_rouge = compute_rouge_scores(base_a_rouge_preds, base_a_rouge_refs)
    base_b_rouge = compute_rouge_scores(base_b_rouge_preds, base_b_rouge_refs)

    # BERTScore
    print("  Computing BERTScore...")
    your_bert = compute_bertscore(your_rouge_preds, your_rouge_refs)
    base_a_bert = compute_bertscore(base_a_rouge_preds, base_a_rouge_refs)
    base_b_bert = compute_bertscore(base_b_rouge_preds, base_b_rouge_refs)

    # ═══════════════════════════════════════════════════════════
    # AGGREGATE ALL METRICS
    # ═══════════════════════════════════════════════════════════
    n = len(all_results)
    def avg(key):
        vals = [r[key] for r in all_results if key in r]
        return sum(vals) / len(vals) if vals else 0

    # Cross-act breakdown
    single_act = [r for r in all_results if r.get('type') == 'single_act']
    cross_act = [r for r in all_results if r.get('type') == 'cross_act']

    def avg_list(items, key):
        vals = [r.get(key, 0) for r in items if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else 0

    final_metrics = {
        # 1. Retrieval
        **retrieval_metrics,

        # 2. Generation (Your System)
        'faithfulness': avg('your_faithfulness'),
        'answer_relevance': avg('your_relevance'),
        'citation_accuracy': avg('your_citation_accuracy'),

        # 3. Hallucination Comparison
        'your_hallucination_rate': avg('your_hallucination'),
        'baseline_a_hallucination_rate': avg('baseline_a_hallucination'),
        'baseline_b_hallucination_rate': avg('baseline_b_hallucination'),

        # Citation Accuracy Comparison
        'your_citation_accuracy_avg': avg('your_citation_accuracy'),
        'baseline_a_citation_accuracy_avg': avg('baseline_a_citation_accuracy'),
        'baseline_b_citation_accuracy_avg': avg('baseline_b_citation_accuracy'),

        # 4. SQuAD EM & F1
        'your_squad_em': your_squad['squad_exact_match'],
        'your_squad_f1': your_squad['squad_f1'],
        'baseline_a_squad_em': base_a_squad['squad_exact_match'],
        'baseline_a_squad_f1': base_a_squad['squad_f1'],
        'baseline_b_squad_em': base_b_squad['squad_exact_match'],
        'baseline_b_squad_f1': base_b_squad['squad_f1'],

        # ROUGE
        'your_rouge1': your_rouge['rouge1'],
        'your_rouge2': your_rouge['rouge2'],
        'your_rougeL': your_rouge['rougeL'],
        'baseline_a_rouge1': base_a_rouge['rouge1'],
        'baseline_a_rouge2': base_a_rouge['rouge2'],
        'baseline_a_rougeL': base_a_rouge['rougeL'],
        'baseline_b_rouge1': base_b_rouge['rouge1'],
        'baseline_b_rouge2': base_b_rouge['rouge2'],
        'baseline_b_rougeL': base_b_rouge['rougeL'],

        # BERTScore
        'your_bertscore_p': your_bert['bertscore_precision'],
        'your_bertscore_r': your_bert['bertscore_recall'],
        'your_bertscore_f1': your_bert['bertscore_f1'],
        'baseline_a_bertscore_f1': base_a_bert['bertscore_f1'],
        'baseline_b_bertscore_f1': base_b_bert['bertscore_f1'],

        # Citation Precision/Recall
        'citation_precision_avg': avg('citation_precision'),
        'citation_recall_avg': avg('citation_recall'),

        # Cross-Act
        'single_act_count': len(single_act),
        'single_act_recall': avg_list(single_act, 'recall'),
        'single_act_citation_prec': avg_list(single_act, 'citation_precision'),
        'cross_act_count': len(cross_act),
        'cross_act_recall': avg_list(cross_act, 'recall'),
        'cross_act_citation_prec': avg_list(cross_act, 'citation_precision'),

        'total_questions': n,
    }

    # ═══════════════════════════════════════════════════════════
    # PRINT RESULTS
    # ═══════════════════════════════════════════════════════════
    print("\n\n")
    print("=" * 70)
    print("  COMPREHENSIVE EVALUATION RESULTS")
    print("=" * 70)

    print("\n┌─ 1. Retrieval Metrics ─────────────────────────────────────┐")
    for k in [3, 5, 10]:
        print(f"│  Recall@{k}:     {final_metrics.get(f'recall@{k}', 0):.4f}                                  │")
        print(f"│  Precision@{k}:  {final_metrics.get(f'precision@{k}', 0):.4f}                                  │")
    print(f"│  MRR:           {final_metrics.get('mrr', 0):.4f}                                  │")
    print(f"└────────────────────────────────────────────────────────────┘")

    print(f"\n┌─ 2. Generation Metrics (Your System) ─────────────────────┐")
    print(f"│  Faithfulness:       {final_metrics['faithfulness']:.4f}                             │")
    print(f"│  Answer Relevance:   {final_metrics['answer_relevance']:.2f} / 5.00                          │")
    print(f"│  Citation Accuracy:  {final_metrics['citation_accuracy']:.4f}                             │")
    print(f"└────────────────────────────────────────────────────────────┘")

    print(f"\n┌─ 3. Hallucination & Citation Comparison ──────────────────┐")
    print(f"│  {'System':<35} {'Hall%':>7} {'CitAcc%':>8} {'Faith':>7}  │")
    print(f"│  {'─'*35} {'─'*7} {'─'*8} {'─'*7}  │")
    print(f"│  {'Baseline A (No RAG)':<35} {final_metrics['baseline_a_hallucination_rate']*100:>6.1f}% {final_metrics['baseline_a_citation_accuracy_avg']*100:>7.1f}%    N/A  │")
    print(f"│  {'Baseline B (Single-Agent RAG)':<35} {final_metrics['baseline_b_hallucination_rate']*100:>6.1f}% {final_metrics['baseline_b_citation_accuracy_avg']*100:>7.1f}%    N/A  │")
    print(f"│  {'Your System (Multi-Agent)':<35} {final_metrics['your_hallucination_rate']*100:>6.1f}% {final_metrics['your_citation_accuracy_avg']*100:>7.1f}% {final_metrics['faithfulness']:.4f}  │")
    print(f"└────────────────────────────────────────────────────────────┘")

    print(f"\n┌─ 4. End-to-End QA (SQuAD / ROUGE / BERTScore) ───────────┐")
    print(f"│                                                            │")
    print(f"│  SQuAD Metrics:                                            │")
    print(f"│  {'System':<35} {'EM':>7} {'F1':>8}              │")
    print(f"│  {'─'*35} {'─'*7} {'─'*8}              │")
    print(f"│  {'Baseline A (No RAG)':<35} {final_metrics['baseline_a_squad_em']:>6.2f}% {final_metrics['baseline_a_squad_f1']:>7.2f}%              │")
    print(f"│  {'Baseline B (Single-Agent RAG)':<35} {final_metrics['baseline_b_squad_em']:>6.2f}% {final_metrics['baseline_b_squad_f1']:>7.2f}%              │")
    print(f"│  {'Your System (Multi-Agent)':<35} {final_metrics['your_squad_em']:>6.2f}% {final_metrics['your_squad_f1']:>7.2f}%              │")
    print(f"│                                                            │")
    print(f"│  ROUGE Scores:                                             │")
    print(f"│  {'System':<35} {'R-1':>6} {'R-2':>6} {'R-L':>6}        │")
    print(f"│  {'─'*35} {'─'*6} {'─'*6} {'─'*6}        │")
    print(f"│  {'Baseline A (No RAG)':<35} {final_metrics['baseline_a_rouge1']:>5.3f} {final_metrics['baseline_a_rouge2']:>5.3f} {final_metrics['baseline_a_rougeL']:>5.3f}        │")
    print(f"│  {'Baseline B (Single-Agent RAG)':<35} {final_metrics['baseline_b_rouge1']:>5.3f} {final_metrics['baseline_b_rouge2']:>5.3f} {final_metrics['baseline_b_rougeL']:>5.3f}        │")
    print(f"│  {'Your System (Multi-Agent)':<35} {final_metrics['your_rouge1']:>5.3f} {final_metrics['your_rouge2']:>5.3f} {final_metrics['your_rougeL']:>5.3f}        │")
    print(f"│                                                            │")
    print(f"│  BERTScore (F1):                                           │")
    print(f"│  {'System':<35} {'BSc-F1':>8}                     │")
    print(f"│  {'─'*35} {'─'*8}                     │")
    print(f"│  {'Baseline A (No RAG)':<35} {final_metrics['baseline_a_bertscore_f1']:>7.4f}                      │")
    print(f"│  {'Baseline B (Single-Agent RAG)':<35} {final_metrics['baseline_b_bertscore_f1']:>7.4f}                      │")
    print(f"│  {'Your System (Multi-Agent)':<35} {final_metrics['your_bertscore_f1']:>7.4f}                      │")
    print(f"│  (Your P={final_metrics['your_bertscore_p']:.4f}  R={final_metrics['your_bertscore_r']:.4f})                       │")
    print(f"└────────────────────────────────────────────────────────────┘")

    print(f"\n┌─ 5. Cross-Act Retrieval ─────────────────────────────────┐")
    print(f"│  Single-Act ({final_metrics['single_act_count']} questions):                             │")
    print(f"│    Recall:     {final_metrics['single_act_recall']:.4f}                                  │")
    print(f"│    Cit. Prec:  {final_metrics['single_act_citation_prec']:.4f}                                  │")
    print(f"│  Cross-Act ({final_metrics['cross_act_count']} questions):                              │")
    print(f"│    Recall:     {final_metrics['cross_act_recall']:.4f}                                  │")
    print(f"│    Cit. Prec:  {final_metrics['cross_act_citation_prec']:.4f}                                  │")
    print(f"└────────────────────────────────────────────────────────────┘")

    print(f"\n  Total Questions Evaluated: {n}")

    # ═══════════════════════════════════════════════════════════
    # SAVE TO FILE
    # ═══════════════════════════════════════════════════════════
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'full_evaluation_results.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'metrics': final_metrics,
            'per_question_results': all_results
        }, f, indent=2, ensure_ascii=False)

    print(f"\n  Full results saved to: {output_path}")
    print("=" * 70)

    return final_metrics


if __name__ == '__main__':
    run_full_evaluation()
