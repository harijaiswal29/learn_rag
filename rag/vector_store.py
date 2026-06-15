"""Step 3 — Vectors -> Retrieval (a tiny vector database, by hand).

A "vector store" does two jobs:
  1. Hold all our chunk vectors (plus the text/source of each chunk).
  2. Given a query vector, return the k chunks whose vectors are most similar.

Real systems (FAISS, Chroma, pgvector, …) add fast approximate indexes so search
stays quick over millions of vectors. With only a handful of chunks we don't need any
of that — a brute-force cosine comparison against every vector is instant and, more
importantly, completely transparent. You can see the entire retrieval algorithm below.

THE SEARCH ALGORITHM
--------------------
  1. Normalize every stored vector to length 1.
  2. Normalize the query vector to length 1.
  3. Dot-product the query against every stored vector -> a similarity score each.
     (For length-1 vectors, dot product == cosine similarity.)
  4. Take the indices of the k highest scores. Those are our most relevant chunks.

METADATA FILTERING (the optional `where` argument)
--------------------------------------------------
Sometimes you don't want to search *everything* — e.g. "only answer from pricing.md".
Each chunk carries metadata (its `source` and `chunk_index`; see loader.Chunk), so we
can let the caller pass a predicate that decides which chunks are even eligible. We rank
*first* and then skip the chunks that fail the predicate — exactly like the "Metadata
Filter" stage in a search diagram strikes rows out of an already-ranked list.

Run this file directly:
    python -m rag.vector_store
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag.config import METADATA_PATH, TOP_K, VECTORS_PATH
from rag.loader import Chunk


class VectorStore:
    def __init__(self) -> None:
        # vectors[i] is the embedding for chunks[i] — the two lists stay parallel.
        self.vectors: np.ndarray | None = None  # shape (N, dim)
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Add chunks and their (already-computed) embeddings to the store."""
        if len(chunks) != len(vectors):
            raise ValueError("Got a different number of chunks and vectors")
        self.chunks.extend(chunks)
        if self.vectors is None:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])

    def search(
        self,
        query_vec: np.ndarray,
        k: int = TOP_K,
        where: Callable[[Chunk], bool] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return the k most similar chunks to `query_vec`, best first.

        Each result is a (Chunk, score) pair, where score is the cosine similarity
        in [-1, 1] (higher = more similar).

        `where` is an optional metadata filter: a function taking a Chunk and
        returning True to keep it. Only chunks that pass are eligible, e.g.
            store.search(q, where=lambda c: c.source == "pricing.md")
        """
        if self.vectors is None or len(self.chunks) == 0:
            return []

        # 1. Normalize stored vectors row-wise. clip() avoids divide-by-zero.
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        normalized = self.vectors / np.clip(norms, 1e-12, None)

        # 2. Normalize the query vector.
        q = query_vec / max(float(np.linalg.norm(query_vec)), 1e-12)

        # 3. One dot product per stored vector == one cosine score per chunk.
        scores = normalized @ q  # shape (N,)

        # 4. argsort gives ascending order; negate to walk chunks best-first.
        #    We collect until we have k, skipping any the metadata filter rejects.
        #    (Filtering after ranking, not before, keeps this transparent: the score
        #    of each kept chunk is unaffected by which others were filtered out.)
        results: list[tuple[Chunk, float]] = []
        for i in np.argsort(-scores):
            chunk = self.chunks[i]
            if where is not None and not where(chunk):
                continue
            results.append((chunk, float(scores[i])))
            if len(results) == k:
                break
        return results

    # --- Persistence ---------------------------------------------------------
    # Indexing (embedding every chunk) is the slow part, so we do it once and save
    # the result. Querying then just loads the saved index.
    def save(self, vectors_path: Path = VECTORS_PATH, metadata_path: Path = METADATA_PATH) -> None:
        if self.vectors is None:
            raise ValueError("Nothing to save — the store is empty")
        vectors_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(vectors_path, self.vectors)
        # The chunk text/source is saved alongside as JSON so row i of the matrix
        # always lines up with entry i of this list.
        metadata_path.write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, vectors_path: Path = VECTORS_PATH, metadata_path: Path = METADATA_PATH) -> "VectorStore":
        store = cls()
        store.vectors = np.load(vectors_path)
        records = json.loads(metadata_path.read_text(encoding="utf-8"))
        store.chunks = [Chunk(**r) for r in records]
        return store


# --- Standalone demo ---------------------------------------------------------
if __name__ == "__main__":
    from rag.embeddings import embed_query, embed_texts
    from rag.loader import build_chunks

    # Build a store from the real sample docs.
    chunks = build_chunks()
    store = VectorStore()
    store.add(chunks, embed_texts([c.text for c in chunks]))
    print(f"Indexed {len(store.chunks)} chunks.\n")

    question = "How much does the Pro plan cost?"
    query_vec = embed_query(question)
    print(f"Query: {question!r}\n")
    for rank, (chunk, score) in enumerate(store.search(query_vec), start=1):
        preview = chunk.text[:160] + ("…" if len(chunk.text) > 160 else "")
        print(f"#{rank}  score={score:.3f}  [{chunk.source} #{chunk.chunk_index}]")
        print(f"     {preview}\n")

    # Same query, but restricted to one document via the metadata filter. Notice the
    # results can only come from faq.md now — every other source is ineligible.
    print("--- same query, filtered to source == 'faq.md' ---\n")
    only_faq = store.search(query_vec, where=lambda c: c.source == "faq.md")
    for rank, (chunk, score) in enumerate(only_faq, start=1):
        preview = chunk.text[:160] + ("…" if len(chunk.text) > 160 else "")
        print(f"#{rank}  score={score:.3f}  [{chunk.source} #{chunk.chunk_index}]")
        print(f"     {preview}\n")
