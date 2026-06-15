"""Step 5 — The whole pipeline, assembled from Steps 1-4.

There are two flows in any RAG system, and they happen at different times:

  INDEXING (build_index) — done once, ahead of time, and re-run only when your
  documents change:
        docs --(Step 1)--> chunks --(Step 2)--> vectors --(Step 3)--> saved index

  QUERYING (answer) — done for every question the user asks:
        question --(Step 2)--> query vector --(Step 3)--> top-k chunks
                 --(Step 4)--> grounded answer

Separating them matters: embedding every chunk is the slow/expensive part, so we pay
that cost once at index time and reuse the saved index for fast queries.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from rag.config import TOP_K
from rag.embeddings import embed_query, embed_texts
from rag.loader import Chunk, build_chunks
from rag.vector_store import VectorStore


def build_index() -> VectorStore:
    """INDEXING flow: load -> chunk -> embed -> store -> save to disk."""
    chunks = build_chunks()                       # Step 1
    vectors = embed_texts([c.text for c in chunks])  # Step 2
    store = VectorStore()                          # Step 3
    store.add(chunks, vectors)
    store.save()
    return store


@dataclass
class Answer:
    """Bundles the model's answer with the chunks it was grounded in.

    Returning the retrieved chunks (not just the text) is what lets the UI show its
    work — the single most useful habit for trusting and debugging a RAG app.
    """

    text: str
    retrieved: list[tuple[Chunk, float]]


def answer(
    question: str,
    store: VectorStore | None = None,
    k: int = TOP_K,
    *,
    where: Callable[[Chunk], bool] | None = None,
    use_hybrid: bool = False,
) -> Answer:
    """QUERYING flow: embed the question, retrieve, then generate a grounded answer.

    The defaults reproduce the original pure-semantic pipeline. The two keyword-only
    options expose the optional retrieval extras (see vector_store / keyword_search /
    hybrid):
      - `where`: a metadata filter (e.g. ``lambda c: c.source == "pricing.md"``).
      - `use_hybrid`: also run keyword search and fuse the two rankings with RRF.
    """
    # Importing generate() here keeps the (key-requiring) Gemini import out of the way
    # until generation is actually needed.
    from rag.generator import generate

    if store is None:
        store = VectorStore.load()  # load the index we built earlier

    if use_hybrid:
        # The keyword index needs no embeddings, so we build it on the fly from the
        # chunks the vector store already holds — no extra persisted file required.
        from rag.hybrid import hybrid_search
        from rag.keyword_search import KeywordIndex

        keyword_index = KeywordIndex(store.chunks)
        retrieved = hybrid_search(question, store, keyword_index, k=k, where=where)
    else:
        query_vec = embed_query(question)               # Step 2 (on the question)
        retrieved = store.search(query_vec, k=k, where=where)  # Step 3

    contexts = [chunk.text for chunk, _score in retrieved]
    text = generate(question, contexts)            # Step 4
    return Answer(text=text, retrieved=retrieved)
