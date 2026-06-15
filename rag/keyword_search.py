"""Step 3b (optional) — Keyword Search, the lexical twin of semantic search.

Semantic search (vector_store.py) matches by *meaning*: "cost" can retrieve a chunk
that says "$8/month" even with no shared words. That is its superpower — and also its
weakness. It can miss an exact term it has never seen embedded clearly: a product code
like "NB-204", a rare proper noun, an error string. Keyword search is the opposite: it
matches *literal words*, so it nails exact terms but is blind to paraphrase.

Because they fail in different ways, production systems often run BOTH and merge the
results ("hybrid search" — see rag/hybrid.py). This module is the keyword half.

HOW WE SCORE (deliberately tiny and transparent)
------------------------------------------------
For each chunk we count how many of its words are query words ("term frequency"),
then divide by the chunk's length so a long chunk doesn't win just by containing more
words. Higher density of query terms => higher score.

    score(chunk) = (occurrences of query terms in chunk) / (number of words in chunk)

Real engines (Lucene, Elasticsearch, BM25, SQLite FTS) refine this with:
  - IDF: rare words count for more than common ones ("Nimbus" beats "the").
  - Saturation + length normalization: the 10th occurrence of a word adds little.
BM25 is the standard formula that bundles those ideas. We skip them here to keep the
mechanism visible in a dozen lines; the shape (more query terms = better) is the same.

Note this index needs NO embedding model and NO API key — it's pure string work, so it
builds instantly at query time from the same chunks the vector store already holds.

Run this file directly:
    python -m rag.keyword_search
"""

from __future__ import annotations

import re
from collections.abc import Callable

from rag.config import TOP_K
from rag.loader import Chunk, build_chunks

# Split text into lowercase word tokens. "[a-z0-9]+" keeps letters/digits and drops
# punctuation, so "Pro," "Pro." and "pro" all become the same token "pro".
_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase a string and return its word tokens."""
    return _WORD.findall(text.lower())


class KeywordIndex:
    """A brute-force lexical index: the keyword-search counterpart to VectorStore.

    Mirrors VectorStore's shape on purpose so hybrid.py can treat the two the same:
    same `search(...) -> [(Chunk, score)]` signature, same optional `where` filter.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        # Pre-tokenize once so search() doesn't re-split every chunk per query.
        # tokens[i] stays parallel to chunks[i], just like vectors[i] in VectorStore.
        self.tokens: list[list[str]] = [tokenize(c.text) for c in chunks]

    def search(
        self,
        query: str,
        k: int = TOP_K,
        where: Callable[[Chunk], bool] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return the k chunks with the highest query-term density, best first.

        `where` is the same metadata filter as VectorStore.search: a predicate that
        a chunk must pass to be eligible. Chunks containing none of the query terms
        score 0 and are dropped entirely.
        """
        query_terms = set(tokenize(query))
        if not query_terms:
            return []

        scored: list[tuple[Chunk, float]] = []
        for chunk, tokens in zip(self.chunks, self.tokens):
            if where is not None and not where(chunk):
                continue
            if not tokens:
                continue
            hits = sum(1 for t in tokens if t in query_terms)
            if hits == 0:
                continue  # no literal overlap — keyword search has nothing to offer
            scored.append((chunk, hits / len(tokens)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]


# --- Standalone demo ---------------------------------------------------------
if __name__ == "__main__":
    index = KeywordIndex(build_chunks())
    print(f"Indexed {len(index.chunks)} chunks (no embeddings needed).\n")

    question = "How much does the Pro plan cost?"
    print(f"Query: {question!r}")
    print(f"Query terms: {sorted(set(tokenize(question)))}\n")
    for rank, (chunk, score) in enumerate(index.search(question), start=1):
        preview = chunk.text[:160] + ("…" if len(chunk.text) > 160 else "")
        print(f"#{rank}  score={score:.3f}  [{chunk.source} #{chunk.chunk_index}]")
        print(f"     {preview}\n")

    print(
        "Keyword search ranks chunks by how many of those literal words appear.\n"
        "Compare with `python -m rag.vector_store`: semantic search can surface a\n"
        "chunk that answers the question using none of these exact words — and miss\n"
        "ones keyword search catches. Hybrid search (rag/hybrid.py) keeps both."
    )
