"""
Semantic index using Google Gemini gemini-embedding-2 + FAISS.

Design decisions:
  - Uses Gemini's `gemini-embedding-2` (3072-dim) via the google-genai SDK.
  - IndexFlatIP (inner product) on L2-normalised vectors gives cosine similarity.
  - The index is built in-memory at startup; for larger corpora it can be
    persisted with `faiss.write_index` / `faiss.read_index`.
  - Embedding calls are batched to stay within Gemini's per-request limits.
  - task_type="RETRIEVAL_DOCUMENT" is used for documents;
    task_type="RETRIEVAL_QUERY" is used for query embeddings — this is
    critical for Gemini's asymmetric embedding model to give best results.
"""
from __future__ import annotations

import time
from typing import Any

import faiss
import numpy as np
from google import genai
from google.genai import types as genai_types

from assistant.config import settings
from assistant.logging_config import get_logger

log = get_logger(__name__)

# gemini-embedding-2 outputs 3072-dimensional vectors
EMBEDDING_DIM = 3072


class SemanticIndex:
    """
    FAISS index backed by Google Gemini embeddings.

    Usage:
        index = SemanticIndex()
        index.build(documents, text_key="search_text")
        results = index.search("algebraic expressions", top_k=3)
    """

    def __init__(self) -> None:
        # Lazy init — client is created on first API call so this class
        # can be instantiated without an API key (e.g. for structural tests).
        self._client: genai.Client | None = None
        self._model = settings.gemini_embedding_model
        self._index: faiss.IndexFlatIP | None = None
        self._documents: list[dict[str, Any]] = []

    @property
    def _api_client(self) -> genai.Client:
        """Return the Gemini client, creating it on first access."""
        if self._client is None:
            if not settings.gemini_api_key:
                raise ValueError(
                    "GEMINI_API_KEY is not set. "
                    
                )
            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    # ── Index building ─────────────────────────────────────────────────────────

    def build(self, documents: list[dict[str, Any]], text_key: str = "search_text") -> None:
        """
        Embed `documents` and build the FAISS index.

        Args:
            documents:  List of dicts, each having at least a `text_key` field.
            text_key:   Key in each dict whose value is the text to embed.
        """
        if not documents:
            log.warning("semantic_index.build_skipped", reason="empty document list")
            return

        texts = [str(doc[text_key]) for doc in documents]
        log.info(
            "semantic_index.building",
            n_documents=len(texts),
            embedding_model=self._model,
        )

        t0 = time.perf_counter()
        embeddings = self._embed_documents(texts)
        elapsed = time.perf_counter() - t0

        log.info(
            "semantic_index.built",
            n_documents=len(texts),
            embedding_dim=embeddings.shape[1],
            elapsed_s=round(elapsed, 2),
        )

        # Build FAISS index (inner product on unit vectors = cosine similarity)
        self._index = faiss.IndexFlatIP(embeddings.shape[1])
        self._index.add(embeddings)
        self._documents = documents

    # ── Search ─────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Semantic search: return top_k documents most similar to query.

        Args:
            query:      Natural language query string.
            top_k:      Max results to return (defaults to settings.semantic_top_k).
            threshold:  Min cosine similarity to include (defaults to settings threshold).

        Returns:
            List of document dicts, each augmented with a `_score` float.
        """
        if self._index is None or not self._documents:
            log.warning("semantic_index.search_skipped", reason="index not built")
            return []

        top_k = top_k or settings.semantic_top_k
        threshold = threshold if threshold is not None else settings.semantic_similarity_threshold

        t0 = time.perf_counter()
        query_vec = self._embed_query(query)
        scores, indices = self._index.search(query_vec, min(top_k, len(self._documents)))
        elapsed = time.perf_counter() - t0

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if float(score) < threshold:
                continue
            results.append({**self._documents[idx], "_score": float(score)})

        log.debug(
            "semantic_index.searched",
            query=query[:60],
            n_results=len(results),
            elapsed_ms=round(elapsed * 1000, 1),
        )
        return results

    # ── Embedding helpers ──────────────────────────────────────────────────────

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        """
        Embed each text individually as RETRIEVAL_DOCUMENT.

        NOTE: gemini-embedding-2 via the google-genai SDK treats a list of
        strings passed to `contents` as a single multi-part document (returns
        only 1 embedding).  We therefore call embed_content once per text to
        obtain one embedding per document, which is the correct behaviour.
        """
        all_embeddings: list[list[float]] = []

        for text in texts:
            response = self._api_client.models.embed_content(
                model=self._model,
                contents=text,          # single string → 1 embedding returned
                config=genai_types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                ),
            )
            all_embeddings.append(response.embeddings[0].values)

        matrix = np.array(all_embeddings, dtype="float32")
        faiss.normalize_L2(matrix)  # in-place normalisation → cosine similarity
        return matrix

    def _embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string as RETRIEVAL_QUERY.
        Asymmetric task types give best results with Gemini's model.
        """
        response = self._api_client.models.embed_content(
            model=self._model,
            contents=query,             # plain string, not a list
            config=genai_types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
            ),
        )
        vec = np.array([response.embeddings[0].values], dtype="float32")
        faiss.normalize_L2(vec)
        return vec

    # ── Diagnostics ────────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._index is not None and len(self._documents) > 0

    @property
    def document_count(self) -> int:
        return len(self._documents)
