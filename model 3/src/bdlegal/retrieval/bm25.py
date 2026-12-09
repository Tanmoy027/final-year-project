import json
import pickle
import os
import argparse
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from bdlegal.retrieval.tokenize_bn import BanglaTokenizer

import re

ENGLISH_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had",
    "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "with", "you", "your", "yours", "yourself", "yourselves"
}

def tokenize_en(text: str) -> List[str]:
    words = re.findall(r'[a-zA-Z0-9]+', text.lower())
    tokens = [w for w in words if w not in ENGLISH_STOPWORDS]
    return tokens if tokens else words

class BM25Retriever:
    def __init__(self, index_dir: str = "indexes/bm25"):
        self.bn_tokenizer = BanglaTokenizer()
        self.en_tokenizer = tokenize_en
        self.bn_index = None
        self.en_index = None
        self.chunks = []
        if os.path.exists(os.path.join(index_dir, "bm25_bn.pkl")):
            self.load(index_dir)
        
    def build(self, chunks_path: str):
        self.chunks = []
        bn_tokenized_corpus = []
        en_tokenized_corpus = []
        
        with open(chunks_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                self.chunks.append(chunk)
                bn_text = f"{chunk.get('contextual_header_bn', '')} {chunk.get('text_bn', '') or ''}".strip()
                en_text = f"{chunk.get('contextual_header_en', '')} {chunk.get('text_en', '') or ''}".strip()
                
                bn_tokens = self.bn_tokenizer.tokenize(bn_text) or ['__empty__']
                en_tokens = self.en_tokenizer(en_text) or ['__empty__']
                
                bn_tokenized_corpus.append(bn_tokens)
                en_tokenized_corpus.append(en_tokens)
                
        self.bn_index = BM25Okapi(bn_tokenized_corpus)
        self.en_index = BM25Okapi(en_tokenized_corpus)
        
    def save(self, index_dir: str):
        os.makedirs(index_dir, exist_ok=True)
        with open(os.path.join(index_dir, 'bm25_bn.pkl'), 'wb') as f:
            pickle.dump(self.bn_index, f)
        with open(os.path.join(index_dir, 'bm25_en.pkl'), 'wb') as f:
            pickle.dump(self.en_index, f)
        with open(os.path.join(index_dir, 'chunks.json'), 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f, ensure_ascii=False)
            
    def load(self, index_dir: str):
        with open(os.path.join(index_dir, 'bm25_bn.pkl'), 'rb') as f:
            self.bn_index = pickle.load(f)
        with open(os.path.join(index_dir, 'bm25_en.pkl'), 'rb') as f:
            self.en_index = pickle.load(f)
        with open(os.path.join(index_dir, 'chunks.json'), 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
            
    def search(self, query: str, lang: str = 'en', top_k: int = 10, act_codes: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if lang == 'bn':
            if self.bn_index is None:
                return []
            tokenized_query = self.bn_tokenizer.tokenize(query)
            scores = self.bn_index.get_scores(tokenized_query) if tokenized_query else []
        else:
            if self.en_index is None:
                return []
            tokenized_query = self.en_tokenizer(query)
            scores = self.en_index.get_scores(tokenized_query) if tokenized_query else []
            
        results = []
        for i, score in enumerate(scores):
            if score > 0:
                chunk = self.chunks[i]
                chunk_act = chunk.get('act_code') or chunk.get('record_id', '').split(':')[0]
                if act_codes and chunk_act not in act_codes:
                    continue
                results.append({"chunk": chunk, "score": float(score)})
                
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build mode")
    parser.add_argument("--chunks", type=str, default="data/processed/chunks.jsonl", help="Chunks path")
    parser.add_argument("--output", type=str, default="indexes/bm25", help="Output directory")
    args = parser.parse_args()
    
    if args.build:
        retriever = BM25Retriever(index_dir=args.output)
        retriever.build(args.chunks)
        retriever.save(args.output)
        print("BM25 index built and saved.")
