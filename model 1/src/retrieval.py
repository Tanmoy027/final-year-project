"""
Phase 2 — Hybrid Retrieval Engine.

Combines BM25 (sparse) and FAISS (dense) retrieval with Reciprocal Rank Fusion,
language-aware routing, and cross-language fallback.
"""

import hashlib
import logging
import os
import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    BM25_TOP_N,
    CROSS_LANG_THRESHOLD,
    EMBEDDING_MODEL,
    FAISS_TOP_N,
    INDEX_DIR,
    RETRIEVAL_TOP_K,
    RRF_K,
    BANGLA_CHAR_THRESHOLD,
    BANGLA_RANGE_START,
    BANGLA_RANGE_END,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Language Detection
# ═══════════════════════════════════════════════════════════════════════════════

def detect_language(text: str) -> str:
    """
    Detect whether the query is in Bangla or English.

    Uses Unicode range detection for Bangla (U+0980–U+09FF).
    Falls back to ``langid`` if the proportion of Bangla characters
    is ambiguous.

    Returns
    -------
    str
        ``'bn'`` for Bangla, ``'en'`` for English.
    """
    if not text or not text.strip():
        return "en"

    # Count Bangla-script characters
    total_alpha = 0
    bangla_chars = 0
    for ch in text:
        if ch.isalpha():
            total_alpha += 1
            if BANGLA_RANGE_START <= ord(ch) <= BANGLA_RANGE_END:
                bangla_chars += 1

    if total_alpha == 0:
        return "en"

    ratio = bangla_chars / total_alpha
    if ratio >= BANGLA_CHAR_THRESHOLD:
        return "bn"
    elif ratio <= 0.05:
        return "en"

    # Ambiguous — try langid as fallback
    try:
        import langid
        lang, _ = langid.classify(text)
        return "bn" if lang == "bn" else "en"
    except ImportError:
        logger.warning("langid not installed; defaulting to English for ambiguous text.")
        return "en"


# ═══════════════════════════════════════════════════════════════════════════════
# BM25 Index
# ═══════════════════════════════════════════════════════════════════════════════

def _tokenize_en(text: str) -> List[str]:
    """Simple whitespace + lowercase tokenizer for English."""
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def _tokenize_bn(text: str) -> List[str]:
    """Whitespace tokenizer for Bangla (no lowering — Bangla has no case)."""
    return re.sub(r"[^\w\s]", " ", text).split()


class BM25Index:
    """
    Wrapper around rank_bm25.BM25Okapi with language-specific tokenization.

    One index is built per language. Documents are stored alongside
    their positions so we can map BM25 results back to Document objects.
    """

    def __init__(self, language: str):
        self.language = language
        self.tokenizer = _tokenize_bn if language == "bn" else _tokenize_en
        self.bm25 = None
        self.doc_ids: List[str] = []        # section_id for each entry
        self.doc_indices: List[int] = []    # position in the flat corpus list

    def build(self, documents: list) -> None:
        """Build BM25 index from a list of Document objects (same language)."""
        from rank_bm25 import BM25Okapi

        corpus_tokens = []
        self.doc_ids = []
        self.doc_indices = []

        for i, doc in enumerate(documents):
            tokens = self.tokenizer(doc.text)
            if tokens:
                corpus_tokens.append(tokens)
                self.doc_ids.append(doc.section_id)
                self.doc_indices.append(i)

        if not corpus_tokens:
            logger.warning("No documents to index for language=%s", self.language)
            return

        self.bm25 = BM25Okapi(corpus_tokens)
        logger.info(
            "BM25 index built: language=%s, documents=%d",
            self.language, len(corpus_tokens),
        )

    def search(self, query: str, top_n: int = BM25_TOP_N) -> List[Tuple[int, float]]:
        """
        Search the BM25 index.

        Returns
        -------
        List of (doc_index, score) tuples, sorted by descending score.
        """
        if self.bm25 is None:
            return []

        tokens = self.tokenizer(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_n]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.doc_indices[idx], float(scores[idx])))
        return results

    def save(self, path: Path) -> None:
        """Persist BM25 index to disk."""
        data = {
            "language": self.language,
            "bm25": self.bm25,
            "doc_ids": self.doc_ids,
            "doc_indices": self.doc_indices,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        logger.info("BM25 index saved to %s", path)

    def load(self, path: Path) -> bool:
        """Load BM25 index from disk. Returns True if successful."""
        if not path.exists():
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.language = data["language"]
        self.bm25 = data["bm25"]
        self.doc_ids = data["doc_ids"]
        self.doc_indices = data["doc_indices"]
        self.tokenizer = _tokenize_bn if self.language == "bn" else _tokenize_en
        logger.info("BM25 index loaded from %s (%d docs)", path, len(self.doc_ids))
        return True


# ═══════════════════════════════════════════════════════════════════════════════
# FAISS Dense Index
# ═══════════════════════════════════════════════════════════════════════════════

class FAISSIndex:
    """
    Dense vector index using FAISS with multilingual sentence-transformer embeddings.

    Indexes all documents (both languages) in a single FAISS index.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model_name = model_name
        self.model = None
        self.index = None
        self.doc_indices: List[int] = []    # maps FAISS position -> corpus position
        self.doc_languages: List[str] = []  # language tag for each entry
        self.dimension: int = 0

    def _load_model(self):
        """Lazy-load the embedding model."""
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model: %s", self.model_name)
            self.model = SentenceTransformer(self.model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info("Model loaded. Embedding dimension: %d", self.dimension)

    def _encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Encode texts using the sentence-transformer model."""
        self._load_model()
        # multilingual-e5-large expects "query: " or "passage: " prefix
        if "e5" in self.model_name.lower():
            texts = [f"passage: {t}" for t in texts]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode a single query."""
        self._load_model()
        text = f"query: {query}" if "e5" in self.model_name.lower() else query
        embedding = self.model.encode(
            [text], normalize_embeddings=True
        )
        return embedding.astype(np.float32)

    def build(self, documents: list, batch_size: int = 64) -> None:
        """
        Build FAISS index from all documents (both languages).

        Parameters
        ----------
        documents : list
            Flat list of Document objects (both EN and BN).
        batch_size : int
            Batch size for embedding computation.
        """
        import faiss

        texts = [doc.text for doc in documents]
        self.doc_indices = list(range(len(documents)))
        self.doc_languages = [doc.language for doc in documents]

        logger.info("Encoding %d documents for FAISS index...", len(texts))
        embeddings = self._encode(texts, batch_size=batch_size)
        self.dimension = embeddings.shape[1]

        # Use Inner Product index (since embeddings are L2-normalized, IP = cosine)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)

        logger.info(
            "FAISS index built: %d vectors, dimension=%d",
            self.index.ntotal, self.dimension,
        )

    def search(
        self,
        query: str,
        top_n: int = FAISS_TOP_N,
        language_filter: Optional[str] = None,
    ) -> List[Tuple[int, float]]:
        """
        Search the FAISS index.

        Parameters
        ----------
        query : str
            The search query.
        top_n : int
            Number of results to return.
        language_filter : str, optional
            If set, only return results matching this language.

        Returns
        -------
        List of (doc_index, score) tuples.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        query_vec = self._encode_query(query)

        # Fetch more results if filtering by language (we may need extras)
        fetch_n = top_n * 3 if language_filter else top_n
        scores, indices = self.index.search(query_vec, min(fetch_n, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc_idx = self.doc_indices[idx]
            if language_filter and self.doc_languages[idx] != language_filter:
                continue
            results.append((doc_idx, float(score)))
            if len(results) >= top_n:
                break

        return results

    def save(self, path: Path) -> None:
        """Save FAISS index and metadata to disk."""
        import faiss

        path = Path(path)
        faiss.write_index(self.index, str(path / "faiss.index"))

        meta = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "doc_indices": self.doc_indices,
            "doc_languages": self.doc_languages,
        }
        with open(path / "faiss_meta.pkl", "wb") as f:
            pickle.dump(meta, f)

        logger.info("FAISS index saved to %s", path)

    def load(self, path: Path) -> bool:
        """Load FAISS index from disk. Returns True if successful."""
        import faiss

        path = Path(path)
        index_file = path / "faiss.index"
        meta_file = path / "faiss_meta.pkl"

        if not index_file.exists() or not meta_file.exists():
            return False

        self.index = faiss.read_index(str(index_file))

        with open(meta_file, "rb") as f:
            meta = pickle.load(f)
        self.model_name = meta["model_name"]
        self.dimension = meta["dimension"]
        self.doc_indices = meta["doc_indices"]
        self.doc_languages = meta["doc_languages"]

        logger.info(
            "FAISS index loaded from %s (%d vectors)", path, self.index.ntotal
        )
        return True


# ═══════════════════════════════════════════════════════════════════════════════
# Reciprocal Rank Fusion (RRF)
# ═══════════════════════════════════════════════════════════════════════════════

def reciprocal_rank_fusion(
    result_lists: List[List[Tuple[int, float]]],
    k: int = RRF_K,
) -> List[Tuple[int, float]]:
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion.

    RRF score for document d = Σ 1/(k + rank_i(d))
    where rank_i(d) is the 1-based rank of d in result list i.

    Parameters
    ----------
    result_lists : list of lists
        Each inner list contains (doc_index, score) tuples from a retriever.
    k : int
        RRF constant (default 60).

    Returns
    -------
    List of (doc_index, fused_score) tuples, sorted by descending score.
    """
    fused_scores: Dict[int, float] = {}

    for results in result_lists:
        for rank, (doc_idx, _score) in enumerate(results, start=1):
            fused_scores[doc_idx] = fused_scores.get(doc_idx, 0.0) + 1.0 / (k + rank)

    sorted_results = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_results


# ═══════════════════════════════════════════════════════════════════════════════
# Hybrid Retrieval Engine
# ═══════════════════════════════════════════════════════════════════════════════

class HybridRetriever:
    """
    Full hybrid retrieval engine: BM25 + FAISS with RRF fusion,
    language-aware routing, and cross-language fallback.
    """

    def __init__(self, documents: list = None):
        """
        Initialize the retriever.

        Parameters
        ----------
        documents : list, optional
            If provided, builds indexes immediately. Otherwise, call ``build()``
            or ``load()`` separately.
        """
        self.documents: list = documents or []
        self.bm25_en = BM25Index(language="en")
        self.bm25_bn = BM25Index(language="bn")
        self.faiss_index = FAISSIndex()

        # Language-separated document lists (references into self.documents)
        self._en_docs: List = []
        self._bn_docs: List = []

        if documents:
            self._split_by_language()

    def _split_by_language(self) -> None:
        """Split the document list by language for BM25 indexing."""
        self._en_docs = [d for d in self.documents if d.language == "en"]
        self._bn_docs = [d for d in self.documents if d.language == "bn"]
        logger.info(
            "Documents split: %d EN, %d BN", len(self._en_docs), len(self._bn_docs)
        )

    def build_indexes(self, batch_size: int = 64) -> None:
        """Build all indexes (BM25 per language + FAISS)."""
        if not self.documents:
            raise ValueError("No documents loaded. Provide documents or call load().")

        self._split_by_language()

        logger.info("Building BM25 indexes...")
        self.bm25_en.build(self._en_docs)
        self.bm25_bn.build(self._bn_docs)

        logger.info("Building FAISS index...")
        self.faiss_index.build(self.documents, batch_size=batch_size)

        logger.info("All indexes built successfully.")

    def save_indexes(self, index_dir: Path = None) -> None:
        """Persist all indexes to disk."""
        index_dir = Path(index_dir or INDEX_DIR)
        index_dir.mkdir(parents=True, exist_ok=True)

        self.bm25_en.save(index_dir / "bm25_en.pkl")
        self.bm25_bn.save(index_dir / "bm25_bn.pkl")
        self.faiss_index.save(index_dir)

        # Also save the document corpus
        with open(index_dir / "documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)

        logger.info("All indexes saved to %s", index_dir)

    def load_indexes(self, index_dir: Path = None) -> bool:
        """Load all indexes from disk. Returns True if successful."""
        index_dir = Path(index_dir or INDEX_DIR)

        docs_path = index_dir / "documents.pkl"
        if not docs_path.exists():
            logger.warning("documents.pkl not found in %s", index_dir)
            return False

        with open(docs_path, "rb") as f:
            self.documents = pickle.load(f)

        self._split_by_language()

        ok = all([
            self.bm25_en.load(index_dir / "bm25_en.pkl"),
            self.bm25_bn.load(index_dir / "bm25_bn.pkl"),
            self.faiss_index.load(index_dir),
        ])

        if ok:
            logger.info("All indexes loaded from %s", index_dir)
        else:
            logger.warning("Some indexes failed to load from %s", index_dir)
        return ok

    def retrieve(
        self,
        query: str,
        k: int = RETRIEVAL_TOP_K,
        method: str = "hybrid",
    ) -> list:
        """
        Retrieve the top-k most relevant documents for a query.

        Parameters
        ----------
        query : str
            The user's query.
        k : int
            Number of results to return.
        method : str
            Retrieval method: ``'hybrid'`` (default), ``'bm25'``, or ``'faiss'``.

        Returns
        -------
        List[Document]
            Top-k documents, ranked by relevance.
        """
        lang = detect_language(query)
        logger.info("Query language detected: %s", lang)

        if method == "bm25":
            return self._retrieve_bm25(query, lang, k)
        elif method == "faiss":
            return self._retrieve_faiss(query, lang, k)
        else:
            return self._retrieve_hybrid(query, lang, k)

    def _retrieve_bm25(self, query: str, lang: str, k: int) -> list:
        """BM25-only retrieval."""
        bm25 = self.bm25_bn if lang == "bn" else self.bm25_en
        lang_docs = self._bn_docs if lang == "bn" else self._en_docs
        results = bm25.search(query, top_n=k)

        docs = []
        for doc_idx, score in results[:k]:
            docs.append(lang_docs[doc_idx])
        return docs

    def _retrieve_faiss(self, query: str, lang: str, k: int) -> list:
        """FAISS-only retrieval."""
        results = self.faiss_index.search(query, top_n=k, language_filter=lang)

        docs = []
        for doc_idx, score in results[:k]:
            docs.append(self.documents[doc_idx])
        return docs

    def _retrieve_hybrid(self, query: str, lang: str, k: int) -> list:
        """
        Hybrid retrieval with RRF fusion and cross-language fallback.

        1. Run BM25 on same-language index.
        2. Run FAISS on same-language filter.
        3. Fuse with RRF.
        4. If top score is below threshold, also search cross-language and blend.
        """
        # Same-language retrieval
        bm25 = self.bm25_bn if lang == "bn" else self.bm25_en
        lang_docs = self._bn_docs if lang == "bn" else self._en_docs
        bm25_results = bm25.search(query, top_n=BM25_TOP_N)

        # Map BM25 local indices to global indices
        bm25_global = []
        for local_idx, score in bm25_results:
            doc = lang_docs[local_idx]
            global_idx = self.documents.index(doc)
            bm25_global.append((global_idx, score))

        faiss_results = self.faiss_index.search(
            query, top_n=FAISS_TOP_N, language_filter=lang
        )

        # Fuse same-language results
        fused = reciprocal_rank_fusion([bm25_global, faiss_results], k=RRF_K)

        # Cross-language fallback
        if not fused or fused[0][1] < CROSS_LANG_THRESHOLD:
            cross_lang = "en" if lang == "bn" else "bn"
            cross_bm25 = self.bm25_en if lang == "bn" else self.bm25_bn
            cross_lang_docs = self._en_docs if lang == "bn" else self._bn_docs
            cross_bm25_results = cross_bm25.search(query, top_n=BM25_TOP_N // 2)

            cross_bm25_global = []
            for local_idx, score in cross_bm25_results:
                doc = cross_lang_docs[local_idx]
                global_idx = self.documents.index(doc)
                cross_bm25_global.append((global_idx, score))

            cross_faiss = self.faiss_index.search(
                query, top_n=FAISS_TOP_N // 2, language_filter=cross_lang
            )

            cross_fused = reciprocal_rank_fusion(
                [cross_bm25_global, cross_faiss], k=RRF_K
            )

            # Blend: same-language results get priority
            seen = {idx for idx, _ in fused}
            for idx, score in cross_fused:
                if idx not in seen:
                    fused.append((idx, score * 0.8))  # slight penalty
                    seen.add(idx)

            logger.info("Cross-language fallback activated (top score was low)")

        # Return top-k documents
        return [self.documents[idx] for idx, _ in fused[:k]]

    def retrieve_with_scores(
        self,
        query: str,
        k: int = RETRIEVAL_TOP_K,
        method: str = "hybrid",
    ) -> List[Tuple]:
        """
        Like ``retrieve()``, but also returns relevance scores.

        Returns
        -------
        List of (Document, score) tuples.
        """
        lang = detect_language(query)

        if method == "bm25":
            bm25 = self.bm25_bn if lang == "bn" else self.bm25_en
            lang_docs = self._bn_docs if lang == "bn" else self._en_docs
            results = bm25.search(query, top_n=k)
            return [(lang_docs[idx], score) for idx, score in results[:k]]

        elif method == "faiss":
            results = self.faiss_index.search(query, top_n=k, language_filter=lang)
            return [(self.documents[idx], score) for idx, score in results[:k]]

        else:
            # Hybrid
            bm25 = self.bm25_bn if lang == "bn" else self.bm25_en
            lang_docs = self._bn_docs if lang == "bn" else self._en_docs
            bm25_results = bm25.search(query, top_n=BM25_TOP_N)

            bm25_global = []
            for local_idx, score in bm25_results:
                doc = lang_docs[local_idx]
                global_idx = self.documents.index(doc)
                bm25_global.append((global_idx, score))

            faiss_results = self.faiss_index.search(
                query, top_n=FAISS_TOP_N, language_filter=lang
            )

            fused = reciprocal_rank_fusion([bm25_global, faiss_results], k=RRF_K)
            return [(self.documents[idx], score) for idx, score in fused[:k]]
