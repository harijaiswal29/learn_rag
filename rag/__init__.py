"""learn_rag — a from-scratch Retrieval-Augmented Generation app, built to learn RAG.

The package is split so each file maps to ONE concept in the RAG pipeline:

    loader.py        Step 1  documents -> chunks
    embeddings.py    Step 2  chunks    -> vectors
    vector_store.py  Step 3  vectors   -> retrieval (cosine similarity)
    generator.py     Step 4  context   -> grounded answer (Gemini)
    pipeline.py      Step 5  ties everything together

Every module is runnable on its own (``python -m rag.<module>``) so you can watch
each stage's output before moving to the next one.
"""
