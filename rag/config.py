"""Shared configuration for the multimodal RAG pipeline.

The Gemini API key is never hardcoded -- it's loaded from the GEMINI_API_KEY
(or GOOGLE_API_KEY) environment variable, optionally via a local .env file.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

GENERATION_MODEL = os.environ.get("GEMINI_GENERATION_MODEL", "gemini-flash-lite-latest")
VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", "gemini-flash-lite-latest")
EMBEDDING_MODEL = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

ROOT_DIR = Path(__file__).parent.parent
PDF_PATH = ROOT_DIR / "Attention is all you need.pdf"
EXTRACTED_DIR = ROOT_DIR / "extracted"
MANIFEST_PATH = EXTRACTED_DIR / "manifest.json"
DESCRIBED_MANIFEST_PATH = EXTRACTED_DIR / "manifest_described.json"

CHROMA_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION", "attention_multimodal_semantic")

RESULTS_DIR = ROOT_DIR / "results"


def require_api_key():
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Put it in a .env file at the project root "
            "(GEMINI_API_KEY=...) or export it as an environment variable before running."
        )
    return GEMINI_API_KEY
