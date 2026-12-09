"""
Run comprehensive performance evaluation on the hybrid retrieval and RAG pipeline.
Saves the results to performance_results.json.
"""

import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Any

from src.agents import get_retriever
from src.evaluate import TEST_CASES, TestCase, _normalise_section
from src.config import PROJECT_ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def evaluate_retrieval(retriever, test_cases: List[TestCase], k_list=[1, 3, 5, 10]) -> Dict[str, Any]:
    detailed_results = []
    
    total_queries = len(test_cases)
    total_time = 0.0
    
    # Metrics accumulators
    precision_sums = {k: 0.0 for k in k_list}
    recall_sums = {k: 0.0 for k in k_list}
    hit_sums = {k: 0 for k in k_list}
    mrr_sum = 0.0
    
    # Breakdown by language and act
    by_language = {"en": {"count": 0, "recall_at_10": 0.0, "hit_at_10": 0}, 
                   "bn": {"count": 0, "recall_at_10": 0.0, "hit_at_10": 0}}
    by_act = {}

    print("\n" + "="*70)
    print(" Running Performance Evaluation...")
    print("="*70)

    for i, tc in enumerate(test_cases, 1):
        start_t = time.perf_counter()
        retrieved_docs = retriever.retrieve(tc.question, k=max(k_list))
        elapsed_ms = (time.perf_counter() - start_t) * 1000
        total_time += elapsed_ms
        
        # Extract section numbers
        retrieved_sections = []
        for doc in retrieved_docs:
            sec = _normalise_section(doc.section_no_en)
            if doc.law_name_en.strip().lower() == tc.expected_act.strip().lower():
                retrieved_sections.append(sec)
        
        # Calculate RR (Reciprocal Rank)
        rr = 0.0
        for rank, sec in enumerate(retrieved_sections, 1):
            if sec in tc.expected_sections:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        # Calculate metrics for each k
        p_at_k = {}
        r_at_k = {}
        hit_at_k = {}
        
        for k in k_list:
            top_k_sections = retrieved_sections[:k]
            hits = set(top_k_sections) & set(tc.expected_sections)
            
            p = len(hits) / k if k > 0 else 0.0
            r = len(hits) / len(tc.expected_sections) if tc.expected_sections else 0.0
            hit = 1 if len(hits) > 0 else 0
            
            p_at_k[f"P@{k}"] = round(p, 4)
            r_at_k[f"R@{k}"] = round(r, 4)
            hit_at_k[f"Hit@{k}"] = hit
            
            precision_sums[k] += p
            recall_sums[k] += r
            hit_sums[k] += hit

        # Category breakdowns
        lang = tc.language
        by_language[lang]["count"] += 1
        by_language[lang]["recall_at_10"] += r_at_k["R@10"]
        by_language[lang]["hit_at_10"] += hit_at_k["Hit@10"]

        act = tc.expected_act
        if act not in by_act:
            by_act[act] = {"count": 0, "recall_at_10": 0.0, "hit_at_10": 0}
        by_act[act]["count"] += 1
        by_act[act]["recall_at_10"] += r_at_k["R@10"]
        by_act[act]["hit_at_10"] += hit_at_k["Hit@10"]

        item_result = {
            "query_no": i,
            "description": tc.description,
            "question": tc.question,
            "language": tc.language,
            "act": tc.expected_act,
            "query_type": tc.query_type,
            "expected_sections": tc.expected_sections,
            "retrieved_sections": retrieved_sections,
            "mrr": round(rr, 4),
            "precision": p_at_k,
            "recall": r_at_k,
            "hit_rate": hit_at_k,
            "latency_ms": round(elapsed_ms, 2)
        }
        detailed_results.append(item_result)
        print(f"[{i:02d}/{total_queries:02d}] {tc.description:<32} | Lang: {tc.language.upper()} | R@10: {r_at_k['R@10']:<5} | Latency: {elapsed_ms:.1f}ms")

    # Averages
    avg_precision = {f"P@{k}": round(precision_sums[k] / total_queries, 4) for k in k_list}
    avg_recall = {f"R@{k}": round(recall_sums[k] / total_queries, 4) for k in k_list}
    avg_hit_rate = {f"Hit@{k}": round(hit_sums[k] / total_queries, 4) for k in k_list}
    avg_mrr = round(mrr_sum / total_queries, 4)
    avg_latency = round(total_time / total_queries, 2)

    # Normalize breakdowns
    for l_key, l_val in by_language.items():
        if l_val["count"] > 0:
            l_val["mean_recall_at_10"] = round(l_val["recall_at_10"] / l_val["count"], 4)
            l_val["hit_rate_at_10"] = round(l_val["hit_at_10"] / l_val["count"], 4)

    for a_key, a_val in by_act.items():
        if a_val["count"] > 0:
            a_val["mean_recall_at_10"] = round(a_val["recall_at_10"] / a_val["count"], 4)
            a_val["hit_rate_at_10"] = round(a_val["hit_at_10"] / a_val["count"], 4)

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_test_queries": total_queries,
        "mean_reciprocal_rank (MRR)": avg_mrr,
        "average_latency_ms": avg_latency,
        "precision": avg_precision,
        "recall": avg_recall,
        "hit_rate": avg_hit_rate,
        "performance_by_language": by_language,
        "performance_by_act": by_act
    }

    return {
        "summary": summary,
        "detailed_queries": detailed_results
    }

def main():
    print("Loading Hybrid Retriever and pre-computed indexes...")
    retriever = get_retriever()
    
    results = evaluate_retrieval(retriever, TEST_CASES)
    
    output_path = PROJECT_ROOT / "performance_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    print("\n" + "="*70)
    print(f" Performance evaluation complete!")
    print(f" Summary saved to: {output_path}")
    print("="*70)
    print("\nOVERALL SUMMARY:")
    print(json.dumps(results["summary"], indent=2))

if __name__ == "__main__":
    main()
