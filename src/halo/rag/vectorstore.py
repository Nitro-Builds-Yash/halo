import os
import threading
from typing import Any, Dict, List, Optional

from halo.core.config import settings
from halo.core.llm import get_embeddings
from halo.core.log import get_logger
from halo.rag.bm25 import BM25Index, native
from halo.rag.reranker import CrossEncoderReranker

logger = get_logger(__name__)

_lock = threading.Lock()
_bm25_index: Optional[BM25Index] = None
_vectorstore = None
_hybrid: Optional["HybridRetriever"] = None


def get_bm25_index() -> BM25Index:
    global _bm25_index
    with _lock:
        if _bm25_index is None:
            _bm25_index = BM25Index(persist_path=os.path.join(settings.CHROMA_PERSIST_DIR, "bm25_index.json"))
        return _bm25_index


def get_vectorstore():
    """Single shared Chroma client (previously a new one was built on every query)."""
    global _vectorstore
    with _lock:
        if _vectorstore is None:
            from langchain_chroma import Chroma

            if settings.CHROMA_HOST:
                import chromadb

                _vectorstore = Chroma(
                    collection_name=settings.COLLECTION_NAME,
                    embedding_function=get_embeddings(),
                    client=chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT),
                )
            else:
                _vectorstore = Chroma(
                    collection_name=settings.COLLECTION_NAME,
                    embedding_function=get_embeddings(),
                    persist_directory=settings.CHROMA_PERSIST_DIR,
                )
        return _vectorstore


def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": settings.TOP_K_RETRIEVE})


def get_hybrid_retriever() -> "HybridRetriever":
    global _hybrid
    if _hybrid is None:
        _hybrid = HybridRetriever()
    return _hybrid


def rrf_fuse(rankings: List[List[str]], k: float = 60) -> List[tuple]:
    """Reciprocal Rank Fusion: score(key) = sum of 1 / (k + rank + 1) over the ranked lists.
    Best first; ties keep first-seen order. Runs in Rust when halo-native is installed."""
    if native:
        return native.rrf_fuse(rankings, float(k))
    scores: Dict[str, float] = {}
    for keys in rankings:
        for rank, key in enumerate(keys):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    """Dense (Chroma) + sparse (BM25) retrieval fused with Reciprocal Rank Fusion,
    then reranked with a cross-encoder. Results are fused on stable chunk IDs."""

    def __init__(self, rrf_k: int = 60, vectorstore=None, bm25: Optional[BM25Index] = None, reranker=None):
        self.vectorstore = vectorstore if vectorstore is not None else get_vectorstore()
        self.bm25 = bm25 if bm25 is not None else get_bm25_index()
        self.reranker = reranker if reranker is not None else CrossEncoderReranker.get_instance()
        self.rrf_k = rrf_k

    @staticmethod
    def _key(item: Dict[str, Any]) -> str:
        return item.get("id") or item.get("metadata", {}).get("chunk_id") or item["content"]

    def _dense(self, query: str, k: int) -> List[Dict[str, Any]]:
        try:
            # Raw distances (lower is closer). Only the order matters here, since results are
            # fused by rank; Chroma's "relevance score" conversion goes negative for L2 distance
            # and logs a warning on every query.
            pairs = self.vectorstore.similarity_search_with_score(query, k=k)
        except Exception:
            logger.exception("Dense search failed")
            return []
        return [{
            "id": doc.metadata.get("chunk_id") or getattr(doc, "id", None),
            "content": doc.page_content,
            "metadata": doc.metadata,
            "dense_distance": float(distance),
        } for doc, distance in pairs]

    def retrieve(self, query: str, top_k: int = 4, use_rerank: bool = True) -> List[Dict[str, Any]]:
        dense = self._dense(query, top_k * 2)
        sparse = self.bm25.search(query, top_k=top_k * 2)

        lookup: Dict[str, Dict[str, Any]] = {}
        rankings = []
        for results in (dense, sparse):
            keys = []
            for item in results:
                key = self._key(item)
                lookup.setdefault(key, item)
                keys.append(key)
            rankings.append(keys)

        fused = [{**lookup[key], "rrf_score": score} for key, score in rrf_fuse(rankings, self.rrf_k)]

        if use_rerank and fused:
            return expand_parents(self.reranker.rerank(query, fused, top_k=top_k))
        return expand_parents(fused[:top_k])


def expand_parents(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Small-to-big: swap each matched chunk for its stored parent window (PARENT_CHUNK_SIZE),
    keeping the best-ranked hit when two chunks share a parent."""
    out, seen = [], set()
    for item in items:
        meta = item.get("metadata") or {}
        parent = meta.get("parent")
        if not parent:
            out.append(item)
            continue
        key = (meta.get("source"), parent[:200])
        if key in seen:
            continue
        seen.add(key)
        header = meta.get("context")
        out.append({**item, "content": f"{header}\n{parent}" if header else parent, "matched": item["content"]})
    return out
