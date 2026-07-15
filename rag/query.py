"""
Retrieval-augmented query: embed the user's question with the same Gemini
embedding model used for indexing, pull the top-k most relevant chunks
(text/table/figure) from the shared Chroma collection, then ask Gemini to
answer using ONLY that retrieved context.
"""
import time

import chromadb
from google import genai
from google.genai import types

import config

MAX_ATTEMPTS = 6


def with_retry(fn):
    """Retry a Gemini API call with backoff on transient errors (503s, rate limits)."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return fn()
        except Exception as e:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            wait = min(3 * (2 ** attempt), 60)
            print(f"  retrying after error: {e} -- waiting {wait}s")
            time.sleep(wait)


SYSTEM_INSTRUCTION = """You are a research assistant answering questions about the paper \
"Attention Is All You Need". Answer ONLY using the CONTEXT provided below, which was \
retrieved from the paper's text, tables, and figures. Do not use outside/general knowledge. \
If the context includes a table or figure description, cite it explicitly (e.g. "According \
to Table 2..." or "As shown in Figure 1..."). If the context is insufficient to answer, say \
so explicitly instead of guessing."""


def get_collection():
    chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return chroma_client.get_collection(config.COLLECTION_NAME)


def embed_query(client, query):
    resp = with_retry(lambda: client.models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=[query],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    ))
    return resp.embeddings[0].values


def retrieve(client, collection, query, k=5):
    query_vec = embed_query(client, query)
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        chunks.append({"text": doc, "metadata": meta, "distance": dist})
    return chunks


def format_context(chunks):
    parts = []
    for i, c in enumerate(chunks, 1):
        m = c["metadata"]
        tag = f"[{i}] type={m['type']} page={m['page']}"
        if m.get("caption"):
            tag += f" caption=\"{m['caption']}\""
        parts.append(f"{tag}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def generate_answer(client, query, chunks):
    context = format_context(chunks)
    prompt = f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nANSWER:"
    response = with_retry(lambda: client.models.generate_content(
        model=config.GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
    ))
    return response.text.strip()


def answer_query(query, k=5, client=None, collection=None):
    config.require_api_key()
    client = client or genai.Client(api_key=config.GEMINI_API_KEY)
    collection = collection or get_collection()

    chunks = retrieve(client, collection, query, k=k)
    answer = generate_answer(client, query, chunks)
    return {"query": query, "retrieved": chunks, "answer": answer}


if __name__ == "__main__":
    import sys
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    q = " ".join(sys.argv[1:])
    if not q:
        # No CLI argument (e.g. launched via an IDE Run button instead of a
        # terminal command) -- ask interactively instead of silently using
        # a hardcoded default question.
        q = input("Enter your question about the paper: ").strip()
    if not q:
        q = "What is multi-head attention?"

    result = answer_query(q)
    print("QUERY:", result["query"])
    print("\nRETRIEVED CONTEXT:")
    print(format_context(result["retrieved"]))
    print("\nANSWER:")
    print(result["answer"])
