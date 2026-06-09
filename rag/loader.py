"""Step 1 — Documents -> Chunks.

WHY CHUNK AT ALL?
-----------------
Two reasons, both central to RAG:

1. Retrieval granularity. We search for the *pieces* of our documents that are most
   relevant to a question. If we embedded a whole 10-page document as one vector, a
   match would drag in 10 pages of mostly-irrelevant text. Small chunks let us pull
   in just the paragraph that actually answers the question.

2. Model windows. Both the embedding model and the LLM have input size limits. Chunks
   keep each piece comfortably inside those limits.

HOW WE CHUNK
------------
A simple, robust default: a sliding window over the words, with some overlap between
neighbouring chunks. The overlap means an idea sitting on a chunk boundary still
appears whole in at least one chunk, so we don't lose it at search time.

Run this file directly to see it work:
    python -m rag.loader
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR


@dataclass
class Chunk:
    """One searchable piece of text, plus where it came from.

    Carrying the `source` (and a per-document index) is what lets us, later on, tell
    the user *which* document an answer was grounded in.
    """

    text: str
    source: str          # filename the chunk came from, e.g. "pricing.md"
    chunk_index: int     # position of this chunk within its source document


def load_documents(data_dir: Path = DATA_DIR) -> list[tuple[str, str]]:
    """Read every .md / .txt file in `data_dir`.

    Returns a list of (filename, full_text) pairs. We keep the filename so chunks can
    remember their origin.
    """
    documents: list[tuple[str, str]] = []
    # sorted() just makes the order deterministic run-to-run.
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
            documents.append((path.name, text))
    return documents


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split `text` into overlapping windows of words.

    Example with chunk_size=5, overlap=2 on words [a b c d e f g]:
        window 1: a b c d e          (start at 0)
        window 2:       d e f g      (start at 5-2 = 3)
    The shared "d e" is the overlap.
    """
    words = text.split()
    if not words:
        return []

    # step = how far we advance the window each time. With overlap, step < chunk_size.
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        # If this window already reached the end, stop — otherwise the range() would
        # emit one more (largely duplicate) trailing chunk.
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(data_dir: Path = DATA_DIR) -> list[Chunk]:
    """The Step 1 entry point: load all documents and chunk each one."""
    all_chunks: list[Chunk] = []
    for source, text in load_documents(data_dir):
        for i, piece in enumerate(chunk_text(text)):
            all_chunks.append(Chunk(text=piece, source=source, chunk_index=i))
    return all_chunks


# --- Standalone demo ---------------------------------------------------------
if __name__ == "__main__":
    chunks = build_chunks()
    print(f"Loaded {len(load_documents())} documents -> {len(chunks)} chunks\n")
    # Show the first chunk of each distinct source so you can see what a chunk looks like.
    seen: set[str] = set()
    for c in chunks:
        if c.source not in seen:
            seen.add(c.source)
            preview = c.text[:200] + ("…" if len(c.text) > 200 else "")
            print(f"[{c.source} #{c.chunk_index}] {preview}\n")
