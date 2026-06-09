"""Step 4 — Context -> Grounded Answer (the "G" in RAG).

This is where the Large Language Model finally appears. But notice how *small* its job
is: we don't ask Gemini to "answer the question from its training knowledge". We hand
it the chunks retrieval already found and ask it to answer **using only those chunks**.

That instruction is the whole point of RAG. It does two things:
  - Grounding: answers come from your documents, so they can be current, private, and
    specific to your data — things the model was never trained on (like our fictional
    Nimbus app).
  - Honesty: if the retrieved context doesn't contain the answer, we tell the model to
    say so instead of inventing something. This is the main lever against hallucination.

We use Google's Gemini via the `google-genai` SDK. The client reads GEMINI_API_KEY
from the environment (loaded from your .env file).

Run this file directly (needs a key) to smoke-test the model:
    python -m rag.generator
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

from rag.config import GEMINI_MODEL

# Load variables from a local .env file into the environment, if present.
load_dotenv()

# The Gemini client is created once and reused.
_client = None


def get_client():
    """Return the shared Gemini client, creating it on first use.

    Raises a friendly error if the API key isn't set, since that's the #1 setup snag.
    """
    global _client
    if _client is None:
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            raise RuntimeError(
                "No Gemini API key found. Copy .env.example to .env and set "
                "GEMINI_API_KEY. Get a free key at https://aistudio.google.com/apikey"
            )
        from google import genai

        # The client auto-detects GEMINI_API_KEY / GOOGLE_API_KEY from the environment.
        _client = genai.Client()
    return _client


def build_prompt(question: str, contexts: list[str]) -> str:
    """Assemble the final prompt: instructions + retrieved context + the question.

    Numbering the context blocks makes it easy for the model (and for you, when
    debugging) to refer to specific sources.
    """
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(contexts, start=1))
    return (
        "You are a helpful assistant for answering questions about a product.\n"
        "Answer the QUESTION using ONLY the information in the CONTEXT below.\n"
        "If the answer is not contained in the context, reply exactly:\n"
        '"I don\'t know based on the provided documents."\n'
        "Do not use any outside knowledge. Be concise.\n\n"
        f"CONTEXT:\n{numbered}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )


def generate(question: str, contexts: list[str]) -> str:
    """Send the grounded prompt to Gemini and return the answer text.

    API calls fail for ordinary, non-bug reasons (quota, billing, a wrong model
    name). We translate those into a short, readable message instead of letting a
    library stack trace bubble up — handling expected API errors cleanly is part of
    building a real app.
    """
    client = get_client()
    prompt = build_prompt(question, contexts)
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
    except Exception as exc:  # noqa: BLE001 — translate any API error to a clear hint
        raise RuntimeError(_explain_api_error(exc)) from exc
    return (response.text or "").strip()


def _explain_api_error(exc: Exception) -> str:
    """Turn a raw Gemini API exception into an actionable one-liner."""
    msg = str(exc)
    if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
        return (
            "Gemini quota/credits exhausted (HTTP 429). Your key is valid, but the "
            "project has no available quota. Check billing/credits at "
            "https://ai.studio/projects, or use a key whose project has free-tier "
            f"quota for '{GEMINI_MODEL}'. Original: {msg}"
        )
    if "NOT_FOUND" in msg or "404" in msg:
        return (
            f"Model '{GEMINI_MODEL}' was not found for your key (HTTP 404). Update "
            "GEMINI_MODEL in rag/config.py — run "
            "`python -c \"from rag.generator import list_available_models as m; "
            "print(m())\"` to see valid IDs. Original: " + msg
        )
    if "PERMISSION_DENIED" in msg or "API_KEY_INVALID" in msg or "401" in msg or "403" in msg:
        return (
            "Gemini rejected the API key (auth error). Double-check GEMINI_API_KEY in "
            f".env. Original: {msg}"
        )
    return f"Gemini request failed: {msg}"


def list_available_models() -> list[str]:
    """Helper: print the model IDs your key can use (handy if GEMINI_MODEL 404s)."""
    client = get_client()
    return [m.name for m in client.models.list()]


# --- Standalone demo ---------------------------------------------------------
if __name__ == "__main__":
    # Hardcoded "retrieved" context so we can test generation in isolation, before
    # the retrieval pieces are wired in.
    demo_context = [
        "The Pro plan costs 8 US dollars per month, or 80 US dollars per year.",
        "The Free plan costs nothing and includes up to 500 notes.",
    ]

    try:
        print("Grounded question (answer IS in the context):")
        print("  Q: How much is Pro per month?")
        print("  A:", generate("How much is Pro per month?", demo_context), "\n")

        print("Off-topic question (answer is NOT in the context):")
        print("  Q: What is the capital of France?")
        print("  A:", generate("What is the capital of France?", demo_context))
    except RuntimeError as exc:
        print(f"\n[could not reach Gemini] {exc}")
