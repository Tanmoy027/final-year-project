import json
import os
import argparse
import numpy as np
from typing import List, Dict, Any, Optional
import faiss

class DenseRetriever:
    def __init__(self, model_name: str = "BAAI/bge-m3", index_dir: str = "indexes/faiss"):
        self.model_name = model_name
        self._model = None
        self.bn_index = None
        self.en_index = None
        self.chunks = []
        if os.path.exists(os.path.join(index_dir, "faiss_bn.index")):
            self.load(index_dir)

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._model.max_seq_length = 512
        return self._model
        
    def build(self, chunks_path: str):
        self.chunks = []
        bn_texts = []
        en_texts = []
        
        with open(chunks_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                self.chunks.append(chunk)
                bn_texts.append(f"{chunk.get('contextual_header_bn', '')} {chunk.get('text_bn', '') or ''}".strip())
                en_texts.append(f"{chunk.get('contextual_header_en', '')} {chunk.get('text_en', '') or ''}".strip())
                
        print(f"Encoding {len(bn_texts)} Bangla chunks...")
        bn_embeddings = self.model.encode(bn_texts, batch_size=32, convert_to_numpy=True, show_progress_bar=True)
        print(f"Encoding {len(en_texts)} English chunks...")
        en_embeddings = self.model.encode(en_texts, batch_size=32, convert_to_numpy=True, show_progress_bar=True)
        
        d = bn_embeddings.shape[1]
        self.bn_index = faiss.IndexFlatIP(d)
        faiss.normalize_L2(bn_embeddings)
        self.bn_index.add(bn_embeddings)
        
        self.en_index = faiss.IndexFlatIP(d)
        faiss.normalize_L2(en_embeddings)
        self.en_index.add(en_embeddings)
        
    def save(self, index_dir: str):
        os.makedirs(index_dir, exist_ok=True)
        faiss.write_index(self.bn_index, os.path.join(index_dir, 'faiss_bn.index'))
        faiss.write_index(self.en_index, os.path.join(index_dir, 'faiss_en.index'))
        with open(os.path.join(index_dir, 'chunks_dense.json'), 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, ensure_ascii=False)
            
    def load(self, index_dir: str):
        bn_p = os.path.join(index_dir, 'faiss_bn.index')
        en_p = os.path.join(index_dir, 'faiss_en.index')
        ch_p = os.path.join(index_dir, 'chunks_dense.json')
        if os.path.exists(bn_p) and os.path.exists(en_p) and os.path.exists(ch_p):
            self.bn_index = faiss.read_index(bn_p)
            self.en_index = faiss.read_index(en_p)
            with open(ch_p, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)
            
    def search(self, query: str, lang: str = 'en', top_k: int = 10, act_codes: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        index = self.bn_index if lang == 'bn' else self.en_index
        if index is None or not self.chunks:
            return []
            
        query_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_emb)
        
        k_fetch = min(len(self.chunks), top_k * 5 if act_codes else top_k)
        distances, indices = index.search(query_emb, k_fetch)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            chunk_act = chunk.get('act_code') or chunk.get('record_id', '').split(':')[0]
            if act_codes and chunk_act not in act_codes:
                continue
            results.append({"chunk": chunk, "score": float(dist)})
            if len(results) >= top_k:
                break
                
        return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build mode")
    parser.add_argument("--chunks", type=str, default="data/processed/chunks.jsonl", help="Chunks path")
    parser.add_argument("--output", type=str, default="indexes/faiss", help="Output directory")
    args = parser.parse_args()
    
    if args.build:
        retriever = DenseRetriever(index_dir=args.output)
        retriever.build(args.chunks)
        retriever.save(args.output)
        print("Dense FAISS index built and saved.")
