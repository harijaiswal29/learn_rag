# learn_rag — Build a RAG app from scratch, step by step

A tiny Retrieval-Augmented Generation (RAG) app, written by hand to **learn how RAG
works** — no LangChain, no LlamaIndex. Every piece is plain, commented Python you can
read top to bottom.

## What is RAG?

A language model only knows what it saw during training. **Retrieval-Augmented
Generation** lets it answer questions about *your* documents by:

1. **Retrieving** the most relevant snippets of your documents for a question, then
2. **Generating** an answer that uses only those snippets as context.

The result: answers grounded in your data (current, private, specific) — and a model
that can say "I don't know" instead of making things up.

```
INDEXING (once):     docs ─▶ chunk ─▶ embed ─▶ store vectors ─▶ save
QUERYING (per Q):    question ─▶ embed ─▶ cosine top-k retrieve ─▶ prompt ─▶ LLM ─▶ answer
```

## The stack

| Stage        | Choice                              | Why                                    |
|--------------|-------------------------------------|----------------------------------------|
| Embeddings   | `sentence-transformers` (local)     | Free, no key, vectors are inspectable  |
| Vector store | hand-written NumPy cosine search    | Fully transparent — see the math       |
| Generation   | Google **Gemini Flash**             | Fast, cheap, your key                  |

## Setup

```bash
# 1. Install dependencies into the existing virtualenv
.venv/bin/pip install -r requirements.txt

# 2. Add your Gemini key (only needed for Step 4 / generation)
cp .env.example .env        # then edit .env and paste your key
# Free key: https://aistudio.google.com/apikey
```

## The steps (run them in order to learn)

Each module is runnable on its own, so you can watch one stage at a time. **Steps 1–3
need no API key.**

```bash
python -m rag.loader        # Step 1: documents -> overlapping chunks
python -m rag.embeddings    # Step 2: text -> vectors; see similarity in action
python -m rag.vector_store  # Step 3: cosine top-k retrieval over the real docs
python -m rag.generator     # Step 4: Gemini answers from given context (needs key)
```

What each step teaches:

- **Step 1 — `rag/loader.py`**: why we chunk (retrieval granularity + model limits)
  and how a sliding window with overlap avoids losing ideas at boundaries.
- **Step 2 — `rag/embeddings.py`**: embeddings turn meaning into geometry; similar
  text → vectors pointing the same way; cosine similarity measures it.
- **Step 3 — `rag/vector_store.py`**: retrieval is just nearest-neighbour search —
  normalize, dot-product, take the top k.
- **Step 4 — `rag/generator.py`**: grounding — instruct the model to answer *only*
  from retrieved context, the core trick against hallucination.

## Putting it together

```bash
python index.py    # build + save the vector index from data/
python ask.py      # interactive Q&A — prints retrieved chunks AND the answer
```

Try a grounded question (`How much is the Pro plan?`) and an off-topic one
(`What's the capital of France?`) to see grounding work both ways. The sample docs
describe a **fictional** app ("Nimbus"), so any correct answer can only come from
retrieval — proof the pipeline works.

## Experiment

All knobs live in `rag/config.py`. Good things to try and observe:

- Change `CHUNK_SIZE` / `CHUNK_OVERLAP` and re-run `python index.py` — how does
  retrieval quality change?
- Change `TOP_K` — more context vs. tighter, cheaper prompts.
- Swap `GEMINI_MODEL` for another Gemini model.

## Where to go next

These extensions map cleanly onto the existing modules:

- **Citations**: `ask.py` already has the source of every retrieved chunk — have the
  prompt cite `[source#index]` in the answer.
- **Smarter chunking**: split on sentences/headings instead of a fixed word window.
- **Evaluation**: a small set of question → expected-answer pairs to measure changes.
- **A real vector DB**: swap `VectorStore` for ChromaDB or FAISS (same interface).
- **Reranking**: retrieve top 20, then re-score with a cross-encoder, keep top 3.
