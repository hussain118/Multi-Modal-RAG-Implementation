"""
Builds the shared multimodal vector store:
  - body text is grouped into semantically coherent chunks (LangChain's
    SemanticChunker, which splits on embedding-distance breakpoints between
    sentences rather than a fixed character/token count)
  - each table/figure becomes one chunk out of its Gemini-vision description
  - every chunk (text, table, figure) is embedded with the SAME Gemini
    embedding model and stored together in one Chroma collection, so
    retrieval searches across modalities at once
"""
import json
import time

import chromadb
from google import genai
from google.genai import types
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.embeddings import Embeddings

import config

MAX_ATTEMPTS = 6


def embed_batch_with_retry(client, model, batch, task_type):
    """Embed one batch of texts, retrying with backoff on transient errors
    (e.g. 503 UNAVAILABLE under high demand, rate limits)."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = client.models.embed_content(
                model=model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return [e.values for e in resp.embeddings]
        except Exception as e:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            wait = min(3 * (2 ** attempt), 60)
            print(f"  embedding retry after error: {e} -- waiting {wait}s")
            time.sleep(wait)


class GeminiEmbeddings(Embeddings):
    """Minimal LangChain Embeddings adapter around the Gemini embedding API,
    only used to drive SemanticChunker's breakpoint detection."""

    def __init__(self, client, model, task_type="SEMANTIC_SIMILARITY", batch_size=16):
        self.client = client
        self.model = model
        self.task_type = task_type
        self.batch_size = batch_size

    def _embed(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            out.extend(embed_batch_with_retry(self.client, self.model, batch, self.task_type))
            time.sleep(0.3)
        return out

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


def embed_texts(client, texts, task_type):
    """Embed with retries; Gemini embed_content also accepts batched contents."""
    vectors = []
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        vectors.extend(embed_batch_with_retry(client, config.EMBEDDING_MODEL, batch, task_type))
        time.sleep(0.3)
    return vectors


def build_text_chunks(items):
    """Reconstruct body text (text + heading items) in reading order, track
    each block's character offset so semantic chunks can be mapped back to a
    page number, then split with SemanticChunker."""
    body_items = [it for it in items if it["type"] in ("text", "heading")]

    full_text = ""
    offset_map = []  # (start, end, page)
    for it in body_items:
        start = len(full_text)
        full_text += it["text"].strip() + "\n\n"
        offset_map.append((start, len(full_text), it["page"]))

    genai_client = genai.Client(api_key=config.GEMINI_API_KEY)
    embeddings = GeminiEmbeddings(genai_client, config.EMBEDDING_MODEL)
    splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")

    chunks = splitter.split_text(full_text)

    def page_for_offset(start, end):
        best_page, best_overlap = None, -1
        for o_start, o_end, page in offset_map:
            overlap = min(end, o_end) - max(start, o_start)
            if overlap > best_overlap:
                best_overlap, best_page = overlap, page
        return best_page

    docs = []
    search_pos = 0
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        idx = full_text.find(chunk, max(0, search_pos - 5))
        if idx == -1:
            idx = full_text.find(chunk)
        start = idx if idx != -1 else search_pos
        end = start + len(chunk)
        search_pos = end
        docs.append({
            "type": "text",
            "page": page_for_offset(start, end),
            "text": chunk,
        })
    return docs


def build_index():
    config.require_api_key()
    items = json.loads(config.DESCRIBED_MANIFEST_PATH.read_text(encoding="utf-8"))

    print("Semantically chunking body text...")
    text_docs = build_text_chunks(items)
    print(f"  -> {len(text_docs)} semantic text chunks")

    visual_docs = []
    for it in items:
        if it["type"] in ("table", "figure"):
            visual_docs.append({
                "type": it["type"],
                "page": it["page"],
                "text": f"{it['caption']}\n\n{it['description']}",
                "caption": it["caption"],
                "image_path": it["image_path"],
            })
    print(f"  -> {len(visual_docs)} table/figure chunks (Gemini vision descriptions)")

    all_docs = text_docs + visual_docs

    print(f"Embedding {len(all_docs)} chunks with {config.EMBEDDING_MODEL} "
          "(shared embedding space for text + tables + figures)...")
    genai_client = genai.Client(api_key=config.GEMINI_API_KEY)
    vectors = embed_texts(genai_client, [d["text"] for d in all_docs], task_type="RETRIEVAL_DOCUMENT")

    print(f"Writing to Chroma collection '{config.COLLECTION_NAME}' at {config.CHROMA_DIR}...")
    chroma_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        chroma_client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.create_collection(
        config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    ids, metadatas, documents = [], [], []
    for i, d in enumerate(all_docs):
        ids.append(f"{d['type']}-{i}")
        documents.append(d["text"])
        meta = {"type": d["type"], "page": d["page"]}
        if "caption" in d:
            meta["caption"] = d["caption"]
        if "image_path" in d:
            meta["image_path"] = d["image_path"]
        metadatas.append(meta)

    collection.add(ids=ids, embeddings=vectors, documents=documents, metadatas=metadatas)
    print(f"Indexed {collection.count()} chunks into '{config.COLLECTION_NAME}'.")
    return collection


if __name__ == "__main__":
    build_index()
