import re
from typing import List, Dict, Any, Optional
from collections import defaultdict
from bdlegal.retrieval.bm25 import BM25Retriever
from bdlegal.retrieval.dense import DenseRetriever

class HybridRetriever:
    def __init__(self, bm25_retriever: Optional[BM25Retriever] = None, dense_retriever: Optional[DenseRetriever] = None):
        self.bm25 = bm25_retriever or BM25Retriever()
        self.dense = dense_retriever or DenseRetriever()
        
    def detect_language(self, query: str) -> str:
        bn_chars = re.findall(r'[\u0980-\u09FF]', query)
        if len(bn_chars) > len(query) * 0.3:
            return 'bn'
        return 'en'
        
    def get_translated_query(self, query: str, src_lang: str) -> str:
        # Cross-lingual query variant (can be enriched by dictionary/LLM)
        return query
        
    def rrf(self, rank_lists: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
        scores = defaultdict(float)
        chunks_map = {}
        
        for rank_list in rank_lists:
            if not rank_list:
                continue
            for rank, item in enumerate(rank_list):
                chunk = item.get('chunk', {})
                chunk_id = f"{chunk.get('record_id', '')}:{chunk.get('chunk_idx', 0)}"
                scores[chunk_id] += 1.0 / (k + rank + 1)
                chunks_map[chunk_id] = chunk
                
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [{"chunk": chunks_map[chunk_id], "score": score} for chunk_id, score in sorted_scores if chunk_id in chunks_map]
        
    def search(self, query: str, top_k: int = 20, act_codes: Optional[List[str]] = None, retrieval_side: str = 'both') -> List[Dict[str, Any]]:
        q_lang = self.detect_language(query)
        alt_lang = 'en' if q_lang == 'bn' else 'bn'
        alt_query = self.get_translated_query(query, q_lang)
        
        rank_lists = []
        
        # bn-BM25, en-BM25, bn-dense, en-dense
        if retrieval_side in ['both', 'orig']:
            bm25_res = self.bm25.search(query, lang=q_lang, top_k=top_k, act_codes=act_codes)
            if bm25_res:
                rank_lists.append(bm25_res)
            try:
                dense_res = self.dense.search(query, lang=q_lang, top_k=top_k, act_codes=act_codes)
                if dense_res:
                    rank_lists.append(dense_res)
            except Exception:
                pass
            
        if retrieval_side in ['both', 'trans']:
            bm25_alt = self.bm25.search(alt_query, lang=alt_lang, top_k=top_k, act_codes=act_codes)
            if bm25_alt:
                rank_lists.append(bm25_alt)
            try:
                dense_alt = self.dense.search(alt_query, lang=alt_lang, top_k=top_k, act_codes=act_codes)
                if dense_alt:
                    rank_lists.append(dense_alt)
            except Exception:
                pass
            
        fused = self.rrf(rank_lists)
        if not fused:
            return []
            
        # Collapse chunks to records (max score)
        record_scores = defaultdict(float)
        record_map = {}
        
        for item in fused:
            rec_id = item['chunk'].get('record_id')
            if not rec_id:
                continue
            if item['score'] > record_scores[rec_id]:
                record_scores[rec_id] = item['score']
                record_map[rec_id] = item['chunk']
                
        collapsed = [{"chunk": record_map[rec_id], "score": score} for rec_id, score in record_scores.items()]
        collapsed.sort(key=lambda x: x['score'], reverse=True)
        
        return collapsed[:top_k]
