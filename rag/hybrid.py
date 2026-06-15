"""Step 3c (optional) — Hybrid Search: run keyword + semantic, then fuse.

We now have two retrievers that fail in different ways:
  - vector_store.search   — semantic (meaning); great at paraphrase, weak on exact terms
  - keyword_search.search — lexical (literal words); great at exact terms, weak on paraphrase

Running both and combining their results ("hybrid search") gets the best of each. This
is the full picture in a typical search-techniques diagram: two parallel searches, an
optional metadata filter on each, then a merge into one final ranked list.

THE FUSION PROBLEM
------------------
We can't just add the two scores together: they live on different scales. Cosine
similarity is in [-1, 1]; our keyword density is "fraction of words that are query
words". A 0.4 from one means nothing like a 0.4 from the other, so summing them lets
whichever scale happens to be larger dominate.

RECIPROCAL RANK FUSION (RRF)
----------------------------
The trick: throw the raw scores away and use only each chunk's *rank* (its position in
a list), which IS comparable across both searches. A chunk at rank r contributes

        1 / (RRF_K + r)

to its fused score, summed over every list it appears in (r starts at 1 for the top
result). Consequences that make this work well:
  - Ranking near the top of EITHER search scores well.
  - Ranking well in BOTH searches stacks up — agreement is rewarded.
  - RRF_K (config.py) softens how much the #1 spot dominates the rest.

Run this file directly:
    python -m rag.hybrid
"""

from __future__ import annotations

from collections.abc import Callable

from rag.config import RRF_K, TOP_K
from rag.keyword_search import KeywordIndex
from rag.loader import Chunk
from rag.vector_store import VectorStore


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[Chunk, float]]],
    rrf_k: int = RRF_K,
) -> list[tuple[Chunk, float]]:
    """Merge several ranked [(Chunk, score)] lists into one, best first, using RRF.

    The incoming per-list scores are intentionally ignored — only position matters.
    The returned float is the fused RRF score (its absolute value is meaningless; only
    the ordering is).
    """
    # A chunk can appear in more than one list, so we accumulate its contributions
    # keyed by what uniquely identifies a chunk: its source file + position within it.
    fused: dict[tuple[str, int], list] = {}  # key -> [accumulated_score, Chunk]
    for ranked in ranked_lists:
        for rank, (chunk, _score) in enumerate(ranked, start=1):
            key = (chunk.source, chunk.chunk_index)
            slot = fused.setdefault(key, [0.0, chunk])
            slot[0] += 1.0 / (rrf_k + rank)

    results = [(chunk, score) for score, chunk in fused.values()]
    results.sort(key=lambda pair: pair[1], reverse=True)
    return results


def hybrid_search(
    question: str,
    store: VectorStore,
    keyword_index: KeywordIndex,
    k: int = TOP_K,
    where: Callable[[Chunk], bool] | None = None,
) -> list[tuple[Chunk, float]]:
    """Retrieve with both searches (each honouring `where`), fuse, return the top k."""
    # Imported here, not at module top, to keep this file importable without loading
    # the embedding model (same lazy-import habit as the rest of the project).
    from rag.embeddings import embed_query

    # Over-fetch from each branch: fusion needs more than k candidates per list to
    # have material to combine. A chunk ranked #4 by one search and #2 by the other
    # can still win overall — but only if we kept #4 around to see it.
    pool = max(k * 5, 10)
    semantic = store.search(embed_query(question), k=pool, where=where)
    keyword = keyword_index.search(question, k=pool, where=where)

    return reciprocal_rank_fusion([semantic, keyword])[:k]


# --- Standalone demo ---------------------------------------------------------
if __name__ == "__main__":
    from rag.embeddings import embed_query, embed_texts
    from rag.loader import build_chunks

    chunks = build_chunks()
    store = VectorStore()
    store.add(chunks, embed_texts([c.text for c in chunks]))
    keyword_index = KeywordIndex(chunks)
    print(f"Indexed {len(chunks)} chunks for both searches.\n")

    question = "How much does the Pro plan cost?"
    print(f"Query: {question!r}\n")

    # Show each branch on its own, then the fused result, so you can see fusion work.
    def show(title, results):
        print(title)
        for rank, (chunk, score) in enumerate(results, start=1):
            print(f"  #{rank}  {score:.3f}  [{chunk.source} #{chunk.chunk_index}]")
        print()

    pool = 5
    show("Semantic (cosine):", store.search(embed_query(question), k=pool))
    show("Keyword (density):", keyword_index.search(question, k=pool))
    show("Hybrid (RRF fused):", hybrid_search(question, store, keyword_index))

    print(
        "The fused list reorders by agreement: chunks both searches liked rise to the\n"
        "top, even if neither ranked them #1. That robustness is the point of hybrid."
    )
