"""CLI: ask questions against the indexed documents (the full RAG loop).

    python ask.py

For every question it prints TWO things on purpose:
  1. the chunks retrieval pulled in, with their similarity scores
  2. the grounded answer Gemini produced from those chunks
Seeing the retrieved chunks next to the answer is how you build a feel for what RAG is
actually doing — and how you debug it when an answer looks wrong.

Requires a Gemini API key (see .env.example) and a built index (run python index.py first).
"""

from rag.config import VECTORS_PATH
from rag.pipeline import answer
from rag.vector_store import VectorStore


def main() -> None:
    if not VECTORS_PATH.exists():
        print("No index found. Build it first with:  python index.py")
        return

    # Load the index once, up front, and reuse it for every question.
    store = VectorStore.load()
    print(f"Loaded index with {len(store.chunks)} chunks.")
    print("Ask a question about Nimbus. Press Enter on an empty line (or Ctrl+C) to quit.\n")

    while True:
        try:
            question = input("Q> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break

        try:
            result = answer(question, store=store)
        except RuntimeError as exc:
            # e.g. quota/billing/model errors from generation — keep the REPL alive.
            print(f"\n  [generation error] {exc}\n")
            continue

        # 1. Show the retrieval step's output.
        print("\n  Retrieved context:")
        for rank, (chunk, score) in enumerate(result.retrieved, start=1):
            preview = chunk.text[:140].replace("\n", " ")
            preview += "…" if len(chunk.text) > 140 else ""
            print(f"    #{rank} score={score:.3f} [{chunk.source}#{chunk.chunk_index}] {preview}")

        # 2. Show the grounded answer.
        print(f"\n  Answer: {result.text}\n")


if __name__ == "__main__":
    main()
