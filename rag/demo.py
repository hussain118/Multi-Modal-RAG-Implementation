"""
Demonstrates the end-to-end multimodal RAG pipeline with sample queries that
each hit a different modality in the shared vector store:
  1. a table-grounded question (BLEU scores)
  2. a figure-grounded question (encoder-decoder architecture)
  3. a text-grounded question (multi-head attention)

Prints query + retrieved context + final answer for each, and saves the full
trace to results/demo_run.json (+ a human-readable results/demo_run.txt).
"""
import json
import sys

from google import genai

import config
from query import answer_query, format_context, get_collection

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

SAMPLE_QUERIES = [
    ("table", "According to the paper, what BLEU score does the Transformer (big) model "
              "achieve on the English-to-German and English-to-French translation tasks, "
              "and how does it compare to the previous state-of-the-art training cost?"),
    ("figure", "Describe the encoder-decoder architecture of the Transformer model shown "
               "in the paper's architecture diagram."),
    ("text", "What is multi-head attention and why does the paper use it instead of a "
             "single attention function?"),
]


def run_demo():
    config.require_api_key()
    config.RESULTS_DIR.mkdir(exist_ok=True)

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    collection = get_collection()

    all_results = []
    text_lines = []

    for modality, query in SAMPLE_QUERIES:
        print("=" * 100)
        print(f"[{modality.upper()}] QUERY: {query}")
        result = answer_query(query, k=5, client=client, collection=collection)

        ctx = format_context(result["retrieved"])
        print("\n--- RETRIEVED CONTEXT ---")
        print(ctx)
        print("\n--- ANSWER ---")
        print(result["answer"])
        print()

        all_results.append({"modality": modality, **result})
        text_lines.append("=" * 100)
        text_lines.append(f"[{modality.upper()}] QUERY: {query}")
        text_lines.append("\n--- RETRIEVED CONTEXT ---")
        text_lines.append(ctx)
        text_lines.append("\n--- ANSWER ---")
        text_lines.append(result["answer"])
        text_lines.append("")

    (config.RESULTS_DIR / "demo_run.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (config.RESULTS_DIR / "demo_run.txt").write_text("\n".join(text_lines), encoding="utf-8")
    print(f"Saved full trace to {config.RESULTS_DIR / 'demo_run.json'} and demo_run.txt")


if __name__ == "__main__":
    run_demo()
