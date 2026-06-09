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


def answer(question: str, store: VectorStore | None = None, k: int = TOP_K) -> Answer:
    """QUERYING flow: embed the question, retrieve, then generate a grounded answer."""
    # Importing generate() here keeps the (key-requiring) Gemini import out of the way
    # until generation is actually needed.
    from rag.generator import generate

    if store is None:
        store = VectorStore.load()  # load the index we built earlier

    query_vec = embed_query(question)              # Step 2 (on the question)
    retrieved = store.search(query_vec, k=k)       # Step 3
    contexts = [chunk.text for chunk, _score in retrieved]
    text = generate(question, contexts)            # Step 4
    return Answer(text=text, retrieved=retrieved)
