"""
Extracts structured, multimodal content from the 'Attention Is All You Need' PDF:
body text, headings, tables, and figures/diagrams/charts.

Text/headings are pulled directly via PyMuPDF font-size heuristics.
Table and figure regions are located via block layout analysis, then rendered
to PNG crops so they can be passed through Gemini's vision capability later
(see describe_visuals.py) instead of being (mis)parsed as text.

Output: extracted/manifest.json + extracted/figures/*.png
"""
import json
import re
from pathlib import Path

import fitz  # PyMuPDF

PDF_PATH = Path(__file__).parent.parent / "Attention is all you need.pdf"
OUT_DIR = Path(__file__).parent.parent / "extracted"
FIG_DIR = OUT_DIR / "figures"

TITLE_SIZE = 15.0
HEADING_SIZE = 11.0
RENDER_DPI = 250
PAGE_MARGIN = 4  # points of padding kept around cropped regions


def block_dominant_size(page, bbox):
    """Median font size of text within bbox, via the raw text dict."""
    sizes = []
    for b in page.get_text("dict", clip=bbox)["blocks"]:
        if b["type"] != 0:
            continue
        for line in b["lines"]:
            for span in line["spans"]:
                sizes.append(span["size"])
    if not sizes:
        return HEADING_SIZE - 1
    sizes.sort()
    return sizes[len(sizes) // 2]


def block_bold_fraction(page, bbox):
    """Fraction of characters in bbox rendered in a bold/medium-weight face.

    Section headings in this PDF (e.g. "3.1 Encoder and Decoder Stacks") are
    the same point size as body text but use a bold/medium font, so a pure
    size threshold misses them; this catches those via font flags/name.
    """
    bold_chars, total_chars = 0, 0
    for b in page.get_text("dict", clip=bbox)["blocks"]:
        if b["type"] != 0:
            continue
        for line in b["lines"]:
            for span in line["spans"]:
                n = len(span["text"])
                total_chars += n
                is_bold = bool(span["flags"] & 16) or any(
                    tag in span["font"] for tag in ("Bold", "Medi", "Black", "Semi")
                )
                if is_bold:
                    bold_chars += n
    return bold_chars / total_chars if total_chars else 0.0


def classify_block(page, bbox, text):
    """Classify a text block using font size first, then text shape.

    Font size is checked before any text-pattern heuristics so that short,
    numeric-looking section headings (e.g. "3.1\\nEncoder and Decoder
    Stacks") are never mistaken for tabular data rows.
    """
    lines = [l for l in text.split("\n") if l.strip()]
    if not lines:
        return "empty"

    if re.match(r"^figure\s+\d+\s*:", lines[0], re.I):
        return "figure_caption"
    if re.match(r"^table\s+\d+\s*:", lines[0], re.I):
        return "table_caption"

    size = block_dominant_size(page, bbox)
    if size >= TITLE_SIZE:
        return "title"
    if len(text.strip()) < 150 and block_bold_fraction(page, bbox) > 0.6:
        return "heading"
    if size >= HEADING_SIZE:
        return "heading" if len(text) < 150 else "prose"

    # body-sized text (~9.5-10.5pt): distinguish prose from tabular fragments
    short_frac = sum(1 for l in lines if len(l.strip()) < 25) / len(lines)
    digit_frac = sum(1 for l in lines if any(c.isdigit() for c in l)) / len(lines)
    if len(lines) >= 3 and short_frac > 0.6 and digit_frac > 0.4:
        return "table_row"
    return "prose"


def render_region(doc, page_index, bbox, name, top_pad=PAGE_MARGIN):
    page = doc[page_index]
    rect = fitz.Rect(bbox)
    rect = fitz.Rect(
        max(page.rect.x0, rect.x0 - PAGE_MARGIN),
        max(page.rect.y0, rect.y0 - top_pad),
        min(page.rect.x1, rect.x1 + PAGE_MARGIN),
        min(page.rect.y1, rect.y1 + PAGE_MARGIN),
    )
    pix = page.get_pixmap(dpi=RENDER_DPI, clip=rect)
    out_path = FIG_DIR / name
    pix.save(out_path)
    return str(out_path.relative_to(OUT_DIR.parent))


def is_real_paragraph(blk):
    """True for blocks that read as prose sentences (ends a table region)."""
    if blk["kind"] in ("title", "heading", "figure_caption", "table_caption"):
        return True
    text = blk["text"].strip()
    return len(text) > 50 and (". " in text or text.endswith("."))


def extract():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(PDF_PATH)

    items = []  # list of dicts: {type, page, text?, image_path?, caption?}
    item_counters = {"table": 0, "figure": 0}

    for page_index in range(doc.page_count):
        page = doc[page_index]
        raw_blocks = page.get_text("blocks")
        raw_blocks = [b for b in raw_blocks if b[6] == 0]  # text blocks only
        raw_blocks.sort(key=lambda b: (round(b[1], 0), b[0]))

        classified = []
        for b in raw_blocks:
            x0, y0, x1, y1, text, bno, btype = b
            bbox = (x0, y0, x1, y1)
            kind = classify_block(page, bbox, text)
            classified.append({"bbox": bbox, "text": text.strip(), "kind": kind})

        i = 0
        prev_block_bottom = page.rect.y0
        while i < len(classified):
            blk = classified[i]

            if blk["kind"] in ("figure_caption", "table_caption"):
                is_table = blk["kind"] == "table_caption"
                region_top = prev_block_bottom
                # figures often have connectors/arrows that start right at the region's
                # top edge (e.g. attention-weight lines above the token row), so pad
                # them a bit more generously than tables by default
                top_pad = PAGE_MARGIN if is_table else 15
                region_bottom = blk["bbox"][3]
                caption_text = blk["text"]
                j = i + 1
                if is_table:
                    # Absorb everything up to the next real paragraph/heading/caption.
                    # Table header cells (e.g. "Model", "BLEU\nTraining Cost (FLOPs)")
                    # get classified as generic short 'prose', not 'table_row', so we
                    # can't require strict table_row here -- only a real paragraph
                    # (long, sentence-shaped text) should end the region.
                    while j < len(classified) and not is_real_paragraph(classified[j]):
                        region_bottom = max(region_bottom, classified[j]["bbox"][3])
                        j += 1
                elif (
                    items
                    and items[-1].get("page") == page_index + 1
                    and items[-1].get("type") == "text"
                    and items[-1].pop("_diagram_label", False)
                ):
                    # A short label directly above this figure (e.g. "Scaled Dot-Product
                    # Attention  Multi-Head Attention" sub-headers) is diagram content, not
                    # standalone body text -- drop it as a separate chunk and instead widen
                    # the crop upward so it's captured as part of the figure image.
                    dropped = items.pop()
                    region_top = min(region_top, dropped["_bbox_top"])
                    top_pad = 15

                region_bbox = (page.rect.x0, region_top, page.rect.x1, region_bottom)
                kind = "table" if is_table else "figure"
                item_counters[kind] += 1
                fname = f"page{page_index+1}_{kind}{item_counters[kind]}.png"
                img_path = render_region(doc, page_index, region_bbox, fname, top_pad=top_pad)
                items.append({
                    "type": kind,
                    "page": page_index + 1,
                    "caption": caption_text,
                    "image_path": img_path,
                })
                prev_block_bottom = region_bottom
                i = j
                continue

            if blk["kind"] in ("title", "heading", "prose"):
                if len(blk["text"]) < 3:
                    prev_block_bottom = blk["bbox"][3]
                    i += 1
                    continue
                # Heuristic: a short, non-sentence prose block immediately followed by a
                # figure caption is almost certainly an in-diagram label, not real body
                # text (e.g. sub-panel titles drawn just above a figure).
                is_diagram_label = (
                    blk["kind"] == "prose"
                    and len(blk["text"]) < 80
                    and not blk["text"].rstrip().endswith(".")
                    and i + 1 < len(classified)
                    and classified[i + 1]["kind"] == "figure_caption"
                )
                items.append({
                    "type": "heading" if blk["kind"] in ("title", "heading") else "text",
                    "level": blk["kind"],
                    "page": page_index + 1,
                    "text": blk["text"],
                    "_diagram_label": is_diagram_label,
                    "_bbox_top": blk["bbox"][1],
                })
                prev_block_bottom = blk["bbox"][3]
                i += 1
                continue

            # stray table_row with no preceding caption on this page (rare, e.g. page numbers)
            if len(blk["text"]) >= 3:
                items.append({"type": "text", "level": "body", "page": page_index + 1, "text": blk["text"]})
            prev_block_bottom = blk["bbox"][3]
            i += 1

    for it in items:
        it.pop("_diagram_label", None)
        it.pop("_bbox_top", None)

    manifest_path = OUT_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    n_text = sum(1 for it in items if it["type"] == "text")
    n_head = sum(1 for it in items if it["type"] == "heading")
    n_tab = sum(1 for it in items if it["type"] == "table")
    n_fig = sum(1 for it in items if it["type"] == "figure")
    print(f"Extracted: {n_text} text blocks, {n_head} headings, {n_tab} tables, {n_fig} figures")
    print(f"Manifest written to {manifest_path}")
    return items


if __name__ == "__main__":
    extract()
