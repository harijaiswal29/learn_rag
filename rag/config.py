"""Central knobs for the whole app.

Keeping every tunable in one place means you can experiment with RAG behaviour by
editing a single file: make chunks bigger, retrieve more neighbours, swap models, etc.
"""

from pathlib import Path

# --- Filesystem layout -------------------------------------------------------
# BASE_DIR is the project root (the folder this file's parent lives in).
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"      # where the source documents live
INDEX_DIR = BASE_DIR / "index"    # where we persist the built vector index

# Files the vector store reads/writes inside INDEX_DIR:
VECTORS_PATH = INDEX_DIR / "vectors.npy"     # the (N, dim) matrix of embeddings
METADATA_PATH = INDEX_DIR / "chunks.json"    # the text + source for each row

# --- Embeddings --------------------------------------------------------------
# all-MiniLM-L6-v2 is the classic "small, fast, good enough" model.
# It outputs 384-dimensional vectors and has a max input window of ~256 tokens.
EMBED_MODEL = "all-MiniLM-L6-v2"

# --- Chunking ----------------------------------------------------------------
# We measure chunks in WORDS (simple and intuitive). Note the numbers below are
# deliberately well under the embedder's ~256-token limit: if a chunk is longer
# than the model's window, the tail gets silently truncated and you lose that text
# from search. Respecting the embedder's window is a real, easy-to-miss RAG gotcha.
CHUNK_SIZE = 120     # words per chunk
CHUNK_OVERLAP = 20   # words shared between consecutive chunks (preserves cross-boundary ideas)

# --- Retrieval ---------------------------------------------------------------
# How many of the most-similar chunks to feed into the prompt as context.
# Bigger = more context (and more tokens/cost); smaller = tighter, cheaper, but
# may miss relevant info. 3 is a sensible starting point.
TOP_K = 3

# --- Generation (Gemini) -----------------------------------------------------
# A "flash" model: fast and cheap, ideal for learning. If this exact ID 404s on
# your key, list available models (see rag/generator.py) and update this string.
GEMINI_MODEL = "gemini-2.5-flash"
