"""
Passes each extracted table/figure crop through Gemini's vision capability so
its meaning is captured in text (for embedding), instead of being skipped.

Reads extracted/manifest.json (from extract.py), adds a "description" field
to every table/figure item, writes extracted/manifest_described.json.
"""
import json
import time

from google import genai
from google.genai import types

import config

TABLE_PROMPT = """You are looking at a cropped image of a table from the research paper \
"Attention Is All You Need" (the Transformer paper). The table's caption is:

"{caption}"

Transcribe the table into clean Markdown (preserve every row/column exactly), then add a \
short paragraph explaining what the table shows and the key takeaway (e.g. which model/row \
performs best, what trend the numbers show). Be precise with numbers."""

FIGURE_PROMPT = """You are looking at a cropped figure/diagram from the research paper \
"Attention Is All You Need" (the Transformer paper). The figure's caption is:

"{caption}"

Describe this figure in detail for someone who cannot see it: what kind of diagram/plot it \
is, its components and how they connect or relate, any labels, and what concept it \
illustrates. If it is an architecture diagram, describe the data flow end to end. If it is \
an attention-weight visualization, describe what the colors/lines represent and what pattern \
they show. Be thorough and specific."""


def describe_visuals():
    config.require_api_key()
    client = genai.Client(api_key=config.GEMINI_API_KEY)

    items = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))

    for item in items:
        if item["type"] not in ("table", "figure"):
            continue

        image_path = config.ROOT_DIR / item["image_path"]
        image_bytes = image_path.read_bytes()
        prompt = (TABLE_PROMPT if item["type"] == "table" else FIGURE_PROMPT).format(
            caption=item["caption"]
        )

        max_attempts = 6
        for attempt in range(max_attempts):
            try:
                response = client.models.generate_content(
                    model=config.VISION_MODEL,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                        prompt,
                    ],
                )
                item["description"] = response.text.strip()
                break
            except Exception as e:
                if attempt == max_attempts - 1:
                    raise
                wait = min(3 * (2 ** attempt), 60)
                print(f"  retrying ({item['type']} p{item['page']}) after error: {e} -- waiting {wait}s")
                time.sleep(wait)

        print(f"described {item['type']} on page {item['page']}: {item['caption'][:60]}...")

    config.DESCRIBED_MANIFEST_PATH.write_text(
        json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nWrote {config.DESCRIBED_MANIFEST_PATH}")
    return items


if __name__ == "__main__":
    describe_visuals()
