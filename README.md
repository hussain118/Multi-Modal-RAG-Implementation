# Multimodal RAG over "Attention Is All You Need"

A retrieval-augmented generation pipeline built on the Transformer paper. It extracts
body text, headings, tables, and figures from the PDF, describes the visual elements
(architecture diagram, attention plots, tables) with Gemini's vision capability,
semantically chunks and embeds everything into one shared Chroma vector store, and
answers questions grounded only in retrieved context (via Gemini generation) — not the
model's general knowledge.

## Setup

1. Install dependencies (already installed in this environment):
   ```
   pip install chromadb google-genai langchain-experimental langchain-google-genai pymupdf pdfplumber python-dotenv
   ```
2. Copy `.env.example` to `.env` and add your Gemini API key:
   ```
   GEMINI_API_KEY=your-key-here
   ```
   The key is read from the environment via `python-dotenv` — never hardcoded in code.

## Pipeline — run these in order

All scripts live in `rag/` and are run from that directory (`cd rag`).

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `python extract.py` | Parses the PDF into text/heading/table/figure blocks; renders tables & figures to PNG crops | `extracted/manifest.json`, `extracted/figures/*.png` |
| 2 | `python describe_visuals.py` | Sends each table/figure crop through Gemini vision to get a grounded description/transcription | `extracted/manifest_described.json` |
| 3 | `python build_index.py` | Semantically chunks body text (LangChain `SemanticChunker`), embeds text + table + figure descriptions with the same Gemini embedding model, writes them to one Chroma collection | `chroma_db/` (collection: `attention_multimodal_semantic`) |
| 4 | `python demo.py` | Runs 3 sample queries spanning table / figure / text modalities end to end | `results/demo_run.json`, `results/demo_run.txt` |

**To run everything from scratch:**
```
cd rag
python extract.py
python describe_visuals.py
python build_index.py
python demo.py
```

Steps 1–3 only need to be re-run if the PDF or chunking/embedding logic changes — the
Chroma collection persists in `chroma_db/` after that.

## Asking your own questions

Once the index is built (steps 1–3 done), ask ad-hoc questions with:
```
python rag/query.py "What optimizer did they use for training?"
```
This prints the query, the retrieved context chunks (with type/page/caption metadata),
and the final grounded answer.

## Files

- `rag/config.py` — central config (model names, paths, API key loading)
- `rag/extract.py` — PDF → structured content (text/headings/tables/figures)
- `rag/describe_visuals.py` — Gemini vision descriptions for tables/figures
- `rag/build_index.py` — semantic chunking + embedding + Chroma storage
- `rag/query.py` — retrieval + grounded generation for a single query
- `rag/demo.py` — end-to-end demo across table/figure/text modalities
- `extracted/` — extraction output (manifest + cropped table/figure images)
- `chroma_db/` — persistent Chroma vector store
- `results/` — saved demo run traces (query + context + answer)
