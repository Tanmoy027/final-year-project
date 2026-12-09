from typing import List, Dict, Any
from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model = CrossEncoder(model_name)
        
    def rerank(self, query: str, results: List[Dict[str, Any]], top_k: int = 10, act_codes: List[str] = None) -> List[Dict[str, Any]]:
        if not results:
            return []
            
        # Optional filter before reranking
        if act_codes:
            results = [r for r in results if r['chunk'].get('act_code') in act_codes]
            
        if len(results) > 50:
            results = results[:50]
            
        pairs = []
        for res in results:
            # Rerank against both bn and en text or whatever is available
            chunk_text = res['chunk'].get('text_bn', '') + " " + res['chunk'].get('text_en', '')
            pairs.append([query, chunk_text])
            
        scores = self.model.predict(pairs)
        
        for i, res in enumerate(results):
            res['rerank_score'] = float(scores[i])
            
        results.sort(key=lambda x: x['rerank_score'], reverse=True)
        return results[:top_k]
