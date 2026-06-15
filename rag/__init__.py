"""learn_rag — a from-scratch Retrieval-Augmented Generation app, built to learn RAG.

The package is split so each file maps to ONE concept in the RAG pipeline:

    loader.py        Step 1  documents -> chunks
    embeddings.py    Step 2  chunks    -> vectors
    vector_store.py  Step 3  vectors   -> retrieval (cosine similarity)
    generator.py     Step 4  context   -> grounded answer (Gemini)
    pipeline.py      Step 5  ties everything together

Optional extras that build on Step 3 to show more advanced retrieval (off by default;
pipeline.answer takes `where=` and `use_hybrid=` to switch them on):

    keyword_search.py  Step 3b  literal word matching (the lexical twin of Step 3)
    hybrid.py          Step 3c  run keyword + semantic and fuse them (RRF)

Every module is runnable on its own (``python -m rag.<module>``) so you can watch
each stage's output before moving to the next one.
"""
