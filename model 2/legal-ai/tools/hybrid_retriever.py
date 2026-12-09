import os
import json
import pickle
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.statute_graph import build_statute_graph, get_law_short_code

# Globals for caching
_BM25_EN = None
_BM25_BN = None
_BM25_NODEIDS_EN = None
_BM25_NODEIDS_BN = None
_FAISS_INDEX = None
_FAISS_METADATA = None
_EMBEDDER = None
_GRAPH = None

DEFAULT_DATASET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'dataset', 'all_laws.json')
DEFAULT_INDEXES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'indexes')
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def build_indexes(dataset_path=None):
    if dataset_path is None:
        dataset_path = DEFAULT_DATASET_PATH
    
    os.makedirs(DEFAULT_INDEXES_DIR, exist_ok=True)
    
    print("Loading graph...")
    graph = build_statute_graph(dataset_path)
    
    corpus_en = []
    corpus_bn = []
    nodeids_en = []
    nodeids_bn = []
    metadata = []
    
    print("Preparing data for indexing...")
    for node, data in graph.nodes(data=True):
        content_en = data.get('content_en', '')
        content_bn = data.get('content_bn', '')
        node_id = data.get('node_id', node)
        
        if content_en:
            corpus_en.append(content_en.lower().split())
            nodeids_en.append(node_id)
            
        if content_bn:
            corpus_bn.append(content_bn.lower().split())
            nodeids_bn.append(node_id)
            
        metadata.append({
            'node_id': node_id,
            'law_name_en': data.get('law_name_en', ''),
            'section_no_en': data.get('section_no_en', ''),
            'section_name_en': data.get('section_name_en', ''),
            'content_en': content_en[:200] if content_en else ''
        })

    print("Building BM25 indexes...")
    bm25_en = BM25Okapi(corpus_en)
    bm25_bn = BM25Okapi(corpus_bn)
    
    with open(os.path.join(DEFAULT_INDEXES_DIR, 'bm25_corpus_en.pkl'), 'wb') as f:
        pickle.dump(bm25_en, f)
    with open(os.path.join(DEFAULT_INDEXES_DIR, 'bm25_corpus_bn.pkl'), 'wb') as f:
        pickle.dump(bm25_bn, f)
    with open(os.path.join(DEFAULT_INDEXES_DIR, 'bm25_nodeids_en.pkl'), 'wb') as f:
        pickle.dump(nodeids_en, f)
    with open(os.path.join(DEFAULT_INDEXES_DIR, 'bm25_nodeids_bn.pkl'), 'wb') as f:
        pickle.dump(nodeids_bn, f)
        
    print("Building FAISS index...")
    embedder = SentenceTransformer(MODEL_NAME)
    
    texts_to_embed = []
    faiss_metadata_filtered = []
    
    for node, data in graph.nodes(data=True):
        content_en = data.get('content_en', '')
        if content_en:
            texts_to_embed.append(content_en)
            faiss_metadata_filtered.append({
                'node_id': data.get('node_id', node),
                'law_name_en': data.get('law_name_en', ''),
                'section_no_en': data.get('section_no_en', ''),
                'section_name_en': data.get('section_name_en', ''),
                'content_en': content_en[:200]
            })

    embeddings = embedder.encode(texts_to_embed, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')
    
    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(embeddings)
    
    faiss.write_index(faiss_index, os.path.join(DEFAULT_INDEXES_DIR, 'faiss_index.bin'))
    with open(os.path.join(DEFAULT_INDEXES_DIR, 'faiss_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(faiss_metadata_filtered, f, ensure_ascii=False)
        
    print("Indexing complete.")
    return len(texts_to_embed)

def _load_indexes():
    global _BM25_EN, _BM25_BN, _BM25_NODEIDS_EN, _BM25_NODEIDS_BN, _FAISS_INDEX, _FAISS_METADATA, _EMBEDDER, _GRAPH
    
    if _BM25_EN is None:
        with open(os.path.join(DEFAULT_INDEXES_DIR, 'bm25_corpus_en.pkl'), 'rb') as f:
            _BM25_EN = pickle.load(f)
        with open(os.path.join(DEFAULT_INDEXES_DIR, 'bm25_corpus_bn.pkl'), 'rb') as f:
            _BM25_BN = pickle.load(f)
        with open(os.path.join(DEFAULT_INDEXES_DIR, 'bm25_nodeids_en.pkl'), 'rb') as f:
            _BM25_NODEIDS_EN = pickle.load(f)
        with open(os.path.join(DEFAULT_INDEXES_DIR, 'bm25_nodeids_bn.pkl'), 'rb') as f:
            _BM25_NODEIDS_BN = pickle.load(f)
            
        _FAISS_INDEX = faiss.read_index(os.path.join(DEFAULT_INDEXES_DIR, 'faiss_index.bin'))
        with open(os.path.join(DEFAULT_INDEXES_DIR, 'faiss_metadata.json'), 'r', encoding='utf-8') as f:
            _FAISS_METADATA = json.load(f)
            
        _EMBEDDER = SentenceTransformer(MODEL_NAME)
        _GRAPH = build_statute_graph(DEFAULT_DATASET_PATH)

def hybrid_retrieve(query: str, lang: str = 'en', top_k: int = 8) -> list[dict]:
    _load_indexes()
    
    if not query.strip():
        return []

    # 1. BM25 Search
    bm25 = _BM25_EN if lang == 'en' else _BM25_BN
    nodeids = _BM25_NODEIDS_EN if lang == 'en' else _BM25_NODEIDS_BN
    
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    
    top_bm25_idx = np.argsort(bm25_scores)[::-1][:15]
    bm25_results = {nodeids[i]: rank for rank, i in enumerate(top_bm25_idx)}
    
    # 2. FAISS Search
    query_embedding = _EMBEDDER.encode([query]).astype('float32')
    D, I = _FAISS_INDEX.search(query_embedding, 15)
    
    faiss_results = {}
    for rank, idx in enumerate(I[0]):
        if idx != -1 and idx < len(_FAISS_METADATA):
            node_id = _FAISS_METADATA[idx]['node_id']
            faiss_results[node_id] = rank
            
    # 3. RRF
    rrf_scores = {}
    all_nodes = set(bm25_results.keys()) | set(faiss_results.keys())
    
    for node_id in all_nodes:
        bm25_rank = bm25_results.get(node_id, 1000)
        faiss_rank = faiss_results.get(node_id, 1000)
        score = 0
        if bm25_rank != 1000:
            score += 1.0 / (bm25_rank + 60)
        if faiss_rank != 1000:
            score += 1.0 / (faiss_rank + 60)
        rrf_scores[node_id] = score
        
    sorted_nodes = sorted(rrf_scores.keys(), key=lambda n: rrf_scores[n], reverse=True)[:top_k]
    
    # 4. Format results
    results = []
    for node_id in sorted_nodes:
        if node_id in _GRAPH:
            data = _GRAPH.nodes[node_id]
            results.append({
                'node_id': node_id,
                'law_name_en': data.get('law_name_en', None),
                'section_no_en': data.get('section_no_en', None),
                'section_no_bn': data.get('section_no_bn', None),
                'section_name_en': data.get('section_name_en', None),
                'section_name_bn': data.get('section_name_bn', None),
                'content_en': data.get('content_en', None),
                'content_bn': data.get('content_bn', None),
                'source_language': data.get('source_language', None),
                'part_no_en': data.get('part_no_en', None),
                'chapter_no_en': data.get('chapter_no_en', None),
                'rrf_score': rrf_scores[node_id]
            })
            
    return results

if __name__ == "__main__":
    print("Building indexes...")
    num_nodes = build_indexes()
    print(f"Indexed {num_nodes} nodes.")
    print("Testing hybrid retrieve...")
    res = hybrid_retrieve('punishment for murder', 'en', 5)
    for r in res:
        print(f"{r['node_id']} (Score: {r['rrf_score']:.4f})")
