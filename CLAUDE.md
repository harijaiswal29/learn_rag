# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A **teaching project**: a minimal Retrieval-Augmented Generation app written by hand to
*learn how RAG works*, deliberately avoiding frameworks (no LangChain/LlamaIndex). Every
module maps to exactly one concept in the pipeline and is heavily commented. The comments
and the step-by-step structure ARE the deliverable — favour clarity over cleverness, keep
each module readable top-to-bottom, and don't "productionize" or strip explanation unless
asked.

## Critical: this uses Gemini, not Claude

Generation goes through **Google Gemini** via the `google-genai` SDK
(`from google import genai`; `genai.Client()` auto-reads `GEMINI_API_KEY`/`GOOGLE_API_KEY`).
Do **not** introduce the Anthropic/Claude SDK here. The `claude-api` skill emits Claude code;
ignore it for this project — the user explicitly chose Gemini.

## Commands

Always use the project virtualenv at `.venv/` (this is not a git repo and assumes no global Python):

```bash
.venv/bin/pip install -r requirements.txt   # first install pulls torch+transformers (large)

.venv/bin/python index.py                    # INDEXING: build + persist the vector index from data/
.venv/bin/python ask.py                      # QUERYING: interactive grounded Q&A (needs GEMINI_API_KEY)

# Run any pipeline stage standalone to inspect its output (the learning mechanism):
.venv/bin/python -m rag.loader               # Step 1: docs -> chunks
.venv/bin/python -m rag.embeddings           # Step 2: text -> vectors + cosine demo
.venv/bin/python -m rag.vector_store         # Step 3: cosine top-k retrieval (+ metadata filter demo)
.venv/bin/python -m rag.generator            # Step 4: Gemini answers from given context (needs key)

# Optional retrieval extras (build on Step 3; off by default in the pipeline):
.venv/bin/python -m rag.keyword_search       # Step 3b: literal keyword search (no model/key)
.venv/bin/python -m rag.hybrid               # Step 3c: keyword + semantic fused with RRF
```

There is **no test suite and no linter** configured. Verification is done by running the
modules/CLIs above and eyeballing output (e.g. similarity scores, retrieved chunks, grounded
answers). When you change something, re-run the relevant stage to confirm.

**Re-run `index.py` whenever `data/` changes or any chunking/embedding knob in
`rag/config.py` changes** — `ask.py` reads the persisted index, it does not rebuild it.

## Architecture

Two flows happen at different times; keeping them separate is the core design idea (embedding
is the slow part, so it's paid once at index time and reused for fast queries):

```
INDEXING (rag/pipeline.build_index, via index.py):
    data/*.md --loader--> Chunks --embeddings--> vectors --vector_store.save--> index/
QUERYING (rag/pipeline.answer, via ask.py):
    question --embeddings--> query vec --vector_store.search (cosine top-k) --generator--> grounded answer
```

`rag/` is one-module-per-concept (`__init__.py` documents the mapping): `loader` → `embeddings`
→ `vector_store` → `generator`, assembled by `pipeline`. `index.py` and `ask.py` are thin CLIs
over `pipeline`.

**Optional retrieval extras (Step 3+).** Three additions illustrate more advanced retrieval; they
are **off by default** — the default path is still pure semantic top-k, so `index.py`/`ask.py`
behave exactly as before:
- *Metadata filter* — `VectorStore.search(..., where=<predicate on Chunk>)` ranks first, then skips
  chunks the predicate rejects (e.g. `where=lambda c: c.source == "pricing.md"`).
- *Keyword search* — `rag/keyword_search.py` (`KeywordIndex`) scores by literal query-term density.
  It's the lexical counterpart to embeddings: no model, no key, built on the fly from `store.chunks`
  (deliberately **not** persisted — it's free to rebuild). Comments point to BM25 as the real upgrade.
- *Hybrid search* — `rag/hybrid.py` runs keyword + semantic and fuses them with Reciprocal Rank
  Fusion (`reciprocal_rank_fusion`), then `hybrid_search`. `pipeline.answer(q, where=…, use_hybrid=True)`
  is the single entry point that turns these on. The browser doc `docs/rag-concepts.html` has a §3+ section.

Things that span files and are easy to get wrong:

- **All tunables live in `rag/config.py`** — model names, `CHUNK_SIZE`/`CHUNK_OVERLAP` (measured
  in **words**), `TOP_K`, and the index paths. Change behaviour there, not inline. `CHUNK_SIZE`
  must stay well under the embedder's ~256-token window or chunk tails get silently truncated.
- **Parallel-array invariant**: `VectorStore.vectors[i]` corresponds to `VectorStore.chunks[i]`.
  Persistence honours this — `index/vectors.npy` (the matrix) and `index/chunks.json` (text +
  source metadata) are row-aligned. Anything that reorders/filters one must do the same to the other.
- **Cosine = normalize then dot product.** `vector_store.search` normalizes rows + query and
  walks `argsort(-scores)` best-first (skipping any `where`-rejected chunks) until it has `k`.
  `embed_texts` returns raw (un-normalized) vectors on purpose; normalization happens at search time.
- **RRF fuses by *rank*, not score, on purpose** (`rag/hybrid.py`): cosine (∈ [-1,1]) and the keyword
  density score live on different scales, so they are not summable. `reciprocal_rank_fusion` ignores the
  incoming scores and uses only list position (`1/(RRF_K+rank)`). Don't "fix" it by adding raw scores.
  Its keyword twin keeps the same parallel-array discipline: `KeywordIndex.tokens[i]` aligns with `chunks[i]`.
- **Lazy, deferred imports are intentional**, not accidental: `sentence_transformers` is imported
  inside `embeddings.get_model()` and `generate` is imported inside `pipeline.answer()`, so that
  key-free / model-free steps stay cheap and don't require a Gemini key. Keep them lazy.
- **Singletons**: the embedding model (`embeddings._model`) and Gemini client (`generator._client`)
  are loaded once and reused. Don't reload per call.
- **Grounding is the whole point of the `generator` prompt**: it instructs the model to answer
  ONLY from the supplied context and otherwise reply *exactly* "I don't know based on the provided
  documents." Changing that prompt changes the app's anti-hallucination behaviour.
- **`generator._explain_api_error()`** translates raw Gemini exceptions (429 quota, 404 model,
  auth) into one-line hints; `ask.py` catches `RuntimeError` to keep the REPL alive. Route new
  expected-API-failure handling through there rather than letting tracebacks surface.

## Environment notes

- `python-dotenv` loads `.env` (gitignored). `.env.example` is the committed template — never put
  a real key there. Steps 1–3 run with no key; only generation (Step 4 / `ask.py`) needs one.
- Embeddings run on **CPU**. A `CUDA ... driver is too old` warning on startup is expected and
  harmless (torch falls back to CPU).
- The sample docs in `data/` describe a **fictional** app ("Nimbus") so that any correct answer
  can only have come from retrieval — useful when verifying the pipeline actually works.
- If `GEMINI_MODEL` in `config.py` 404s for a given key, list valid IDs via
  `rag.generator.list_available_models()` and update the constant.
