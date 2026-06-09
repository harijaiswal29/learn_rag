"""CLI: build the vector index from everything in data/.

Run this whenever you add or change documents:
    python index.py

It loads + chunks + embeds every document and writes the index to ./index/.
No API key needed — indexing is entirely local.
"""

from rag.config import DATA_DIR, INDEX_DIR
from rag.pipeline import build_index

if __name__ == "__main__":
    print(f"Reading documents from: {DATA_DIR}")
    store = build_index()
    n_chunks = len(store.chunks)
    dim = store.vectors.shape[1] if store.vectors is not None else 0
    print(f"Indexed {n_chunks} chunks as {dim}-dimensional vectors.")
    print(f"Saved index to: {INDEX_DIR}")
    print("\nNext: ask questions with  python ask.py")
