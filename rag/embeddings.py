"""Step 2 — Text -> Vectors (embeddings).

WHAT IS AN EMBEDDING?
---------------------
An embedding model reads a piece of text and outputs a fixed-length list of numbers
(a "vector"). The magic property: texts with similar *meaning* get vectors that point
in similar *directions*. "How much is the Pro plan?" and "Pro costs $8/month" land
close together even though they share almost no words.

That property is the entire basis of retrieval: to find relevant text, we turn the
question into a vector and look for the document vectors nearest to it.

We use `all-MiniLM-L6-v2`, which runs locally (no API key, no cost) and returns
384-dimensional vectors. The first run downloads the model (~90 MB) and caches it.

MEASURING SIMILARITY: COSINE SIMILARITY
---------------------------------------
We compare two vectors by the cosine of the angle between them:
    cosine(a, b) = (a · b) / (|a| * |b|)
- 1.0  => same direction (very similar meaning)
- 0.0  => perpendicular (unrelated)
- < 0  => opposite
If we first scale every vector to length 1 ("normalize"), the cosine is just the dot
product a · b — which is cheap and exactly what the vector store will use.

Run this file directly to build intuition:
    python -m rag.embeddings
"""

from __future__ import annotations

import numpy as np

from rag.config import EMBED_MODEL

# Loading the model takes a second or two, so we load it ONCE and reuse it. This
# module-level cache is filled lazily the first time get_model() is called.
_model = None


def get_model():
    """Return the shared SentenceTransformer instance, loading it on first use."""
    global _model
    if _model is None:
        # Imported here (not at top of file) so that just importing this module is
        # cheap — and so Steps that don't embed don't pay the import cost.
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of strings into a (len(texts), 384) float32 matrix.

    One row per input text. We keep them as raw (un-normalized) vectors here; the
    vector store normalizes when it searches.
    """
    model = get_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    """Convenience wrapper to embed a single string, returning a 1-D vector."""
    return embed_texts([text])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors (see module docstring)."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# --- Standalone demo ---------------------------------------------------------
if __name__ == "__main__":
    sentences = [
        "How much does the Pro plan cost?",   # 0
        "Pro is eight dollars per month.",     # 1  (related to 0)
        "The mascot is a grey cloud named Pip.",  # 2  (unrelated to 0)
    ]
    vecs = embed_texts(sentences)
    print(f"Embedded {len(sentences)} sentences -> matrix shape {vecs.shape}")
    print("(each row is one sentence, each column one of the 384 dimensions)\n")

    print("Cosine similarity of sentence 0 vs the others:")
    for i in (1, 2):
        sim = cosine_similarity(vecs[0], vecs[i])
        print(f"  0 <-> {i}: {sim:.3f}   ({sentences[i]!r})")
    print(
        "\nNotice 0<->1 (same topic, different words) scores higher than 0<->2.\n"
        "That gap is exactly what retrieval exploits."
    )
