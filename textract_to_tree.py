#!/usr/bin/env python3
"""
textract_to_tree.py

Turn Amazon Textract AnalyzeDocument output (FeatureTypes = LAYOUT + TABLES)
into a PageIndex-style JSON tree of nodes.

Output shape
------------
{
  "doc_name": "CSR-1234",
  "page_count": 120,
  "structure": [
    {
      "node_id": "0001",
      "title": "9 INVESTIGATIONAL PLAN",
      "level": 1,
      "start_index": 12,        # page where the heading is (1-based)
      "end_index": 30,          # last page with content of this node or its children
      "summary": null,          # fill later with an LLM (bottom-up)
      "text": "...",
      "tables":  [{"page": 13, "title": "...", "markdown": "| ... |", "min_confidence": 97.2}],
      "figures": [{"page": 14, "bbox": {...}, "text": "..."}],
      "min_confidence": 95.1,   # lowest OCR confidence in this node's own content
      "needs_review": false,    # true if min_confidence < --review-threshold
      "nodes": [ ...children... ]
    }
  ]
}

How headings get their level
----------------------------
1. Numbered headings ("9", "9.4", "9.4.1 ...") -> level = number of parts.
   CSRs follow ICH E3 numbering, so this covers most headings.
2. "Appendix ..." / "Annex ..." -> level 1.
3. Other headings -> level whose typical font height is closest
   (font height is learned from the numbered headings in the same document).
4. Document with no numbering at all -> font heights ranked, biggest = level 1.

Page headers, footers and page numbers are dropped so running text like
"Confidential" does not pollute the nodes.

Usage
-----
  # Textract JSON you already saved (one response, or a list of paged responses)
  python textract_to_tree.py --file textract.json -o tree.json --doc-name CSR-1234

  # Run Textract on a PDF in S3 (async API, polls until done)
  python textract_to_tree.py --s3 s3://my-bucket/docs/csr.pdf -o tree.json --save-raw raw.json

  # Existing Textract job id
  python textract_to_tree.py --job-id abc123 -o tree.json

boto3 is only needed for --s3 / --job-id. Inside FastAPI, run this in a worker
or with asyncio.to_thread(...) because boto3 and the parsing are blocking.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Iterable

Block = dict[str, Any]

SKIP_TYPES = {"LAYOUT_HEADER", "LAYOUT_FOOTER", "LAYOUT_PAGE_NUMBER"}
HEADER_TYPES = {"LAYOUT_TITLE", "LAYOUT_SECTION_HEADER"}

# "9", "9.4", "9.4.1", "16.1.1" + space. First part is 1-2 digits so a year
# like "2023 Results" is not read as a section number.
NUMBERED_RE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,3})*)\.?\s+\S")
APPENDIX_RE = re.compile(r"^\s*(appendix|annex)\b", re.IGNORECASE)

REVIEW_THRESHOLD = 90.0


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def join_lines(lines: Iterable[str]) -> str:
    """Join OCR lines into one paragraph and repair end-of-line hyphenation."""
    out = ""
    for line in lines:
        line = (line or "").strip()
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-") and line[:1].islower():
            out = out[:-1] + line
        else:
            out += " " + line
    return out


def bbox(block: Block) -> dict[str, float]:
    b = block.get("Geometry", {}).get("BoundingBox", {})
    return {k: round(float(b.get(k, 0.0)), 4) for k in ("Left", "Top", "Width", "Height")}


def overlap_ratio(a: dict[str, float], b: dict[str, float]) -> float:
    """Intersection area / area of the smaller box (0..1)."""
    ix = max(0.0, min(a["Left"] + a["Width"], b["Left"] + b["Width"]) - max(a["Left"], b["Left"]))
    iy = max(0.0, min(a["Top"] + a["Height"], b["Top"] + b["Height"]) - max(a["Top"], b["Top"]))
    smaller = min(a["Width"] * a["Height"], b["Width"] * b["Height"])
    return (ix * iy) / smaller if smaller > 0 else 0.0


def numbered_depth(title: str) -> int | None:
    m = NUMBERED_RE.match(title)
    return len(m.group(1).split(".")) if m else None


# --------------------------------------------------------------------------
# Textract block access
# --------------------------------------------------------------------------
class TextractDoc:
    def __init__(self, blocks: list[Block]):
        self.blocks = blocks
        self.by_id = {b["Id"]: b for b in blocks}
        self.page_count = sum(1 for b in blocks if b["BlockType"] == "PAGE") or 1
        self.tables_by_page: dict[int, list[Block]] = {}
        for b in blocks:
            if b["BlockType"] == "TABLE":
                self.tables_by_page.setdefault(b.get("Page", 1), []).append(b)
        self._used_tables: set[str] = set()

    def children(self, block: Block, rel_type: str = "CHILD") -> Iterable[Block]:
        for rel in block.get("Relationships") or []:
            if rel.get("Type") == rel_type:
                for cid in rel.get("Ids", []):
                    child = self.by_id.get(cid)
                    if child is not None:
                        yield child

    def lines(self, block: Block) -> list[Block]:
        """All LINE blocks under a layout block (goes through nested layout blocks)."""
        out: list[Block] = []
        for child in self.children(block):
            t = child["BlockType"]
            if t == "LINE":
                out.append(child)
            elif t.startswith("LAYOUT_"):
                out.extend(self.lines(child))
        return out

    def text(self, block: Block) -> str:
        return join_lines(l.get("Text", "") for l in self.lines(block))

    def min_conf(self, block: Block) -> float | None:
        confs = [l.get("Confidence") for l in self.lines(block) if l.get("Confidence") is not None]
        return min(confs) if confs else None

    def heading_height(self, block: Block) -> float:
        hs = [bbox(l)["Height"] for l in self.lines(block)]
        return statistics.median(hs) if hs else 0.0

    # ---- tables ----------------------------------------------------------
    def table_for_layout(self, layout_block: Block) -> Block | None:
        """Find the TABLE block that sits under a LAYOUT_TABLE block."""
        page = layout_block.get("Page", 1)
        lb = bbox(layout_block)
        best, best_score = None, 0.0
        for tb in self.tables_by_page.get(page, []):
            if tb["Id"] in self._used_tables:
                continue
            score = overlap_ratio(lb, bbox(tb))
            if score > best_score:
                best, best_score = tb, score
        if best is not None and best_score >= 0.5:
            self._used_tables.add(best["Id"])
            return best
        return None

    def _plain_text(self, block: Block) -> str:
        parts = []
        for c in self.children(block):
            if c["BlockType"] in ("WORD", "LINE"):
                parts.append(c.get("Text", ""))
            elif c["BlockType"] == "SELECTION_ELEMENT":
                parts.append("[x]" if c.get("SelectionStatus") == "SELECTED" else "[ ]")
        return " ".join(p for p in parts if p)

    def table_title(self, table: Block) -> str | None:
        titles = [self._plain_text(t) for t in self.children(table, "TABLE_TITLE")]
        titles = [t for t in titles if t]
        return " ".join(titles) or None

    def table_markdown(self, table: Block) -> tuple[str, float | None]:
        cells = [c for c in self.children(table) if c["BlockType"] == "CELL"]
        if not cells:
            return "", None
        n_rows = max(c["RowIndex"] for c in cells)
        n_cols = max(c["ColumnIndex"] for c in cells)
        grid = [["" for _ in range(n_cols)] for _ in range(n_rows)]
        confs = []
        for c in cells:
            grid[c["RowIndex"] - 1][c["ColumnIndex"] - 1] = self._plain_text(c).replace("|", "\\|")
            if c.get("Confidence") is not None:
                confs.append(c["Confidence"])
        rows = ["| " + " | ".join(r) + " |" for r in grid]
        sep = "| " + " | ".join("---" for _ in range(n_cols)) + " |"
        md = "\n".join([rows[0], sep, *rows[1:]])
        return md, (min(confs) if confs else None)


# --------------------------------------------------------------------------
# Heading levels
# --------------------------------------------------------------------------
def height_bands(heights: list[float], tol: float = 0.10, max_levels: int = 4) -> dict[int, float]:
    """Group similar font heights; biggest band = level 1."""
    bands: list[float] = []
    for h in sorted({round(x, 4) for x in heights if x > 0}, reverse=True):
        if bands and abs(bands[-1] - h) / bands[-1] <= tol:
            continue
        bands.append(h)
    return {i + 1: b for i, b in enumerate(bands[:max_levels])}


def assign_levels(headings: list[dict[str, Any]]) -> None:
    """Set h["level"] on every heading dict (title, height, type)."""
    heights_per_level: dict[int, list[float]] = {}
    for h in headings:
        h["level"] = numbered_depth(h["title"])
        if h["level"] and h["height"] > 0:
            heights_per_level.setdefault(h["level"], []).append(h["height"])

    typical = {lvl: statistics.median(v) for lvl, v in heights_per_level.items()}
    if not typical:
        typical = height_bands([h["height"] for h in headings])

    for h in headings:
        if h["level"] is not None:
            continue
        if APPENDIX_RE.match(h["title"]):
            h["level"] = 1
        elif typical and h["height"] > 0:
            h["level"] = min(typical, key=lambda lvl: abs(typical[lvl] - h["height"]))
        else:
            h["level"] = None  # build_tree makes it a child of the current section


# --------------------------------------------------------------------------
# Tree building
# --------------------------------------------------------------------------
def _new_node(title: str, level: int, page: int) -> dict[str, Any]:
    return {"title": title, "level": level, "start_index": page,
            "_paras": [], "_pages": {page}, "_confs": [],
            "tables": [], "figures": [], "nodes": []}


def _finalize(nodes: list[dict[str, Any]], counter: list[int], threshold: float) -> list[dict[str, Any]]:
    out = []
    for n in nodes:
        counter[0] += 1
        node_id = f"{counter[0]:04d}"
        children = _finalize(n["nodes"], counter, threshold)
        end = max([*n["_pages"], *(c["end_index"] for c in children)])
        confs = [c for c in n["_confs"] if c is not None]
        min_conf = round(min(confs), 1) if confs else None
        out.append({
            "node_id": node_id,
            "title": n["title"],
            "level": n["level"],
            "start_index": n["start_index"],
            "end_index": end,
            "summary": None,
            "text": "\n\n".join(n["_paras"]),
            "tables": n["tables"],
            "figures": n["figures"],
            "min_confidence": min_conf,
            "needs_review": min_conf is not None and min_conf < threshold,
            "nodes": children,
        })
    return out


def build_tree(blocks: list[Block], doc_name: str | None = None,
               review_threshold: float = REVIEW_THRESHOLD) -> dict[str, Any]:
    doc = TextractDoc(blocks)

    # LAYOUT_TEXT blocks inside a LAYOUT_LIST are handled by the list itself.
    nested = {c["Id"] for b in blocks if b["BlockType"] == "LAYOUT_LIST" for c in doc.children(b)}
    items = [b for b in blocks
             if b["BlockType"].startswith("LAYOUT_")
             and b["BlockType"] not in SKIP_TYPES
             and b["Id"] not in nested]
    items.sort(key=lambda b: b.get("Page", 1))  # stable: keeps Textract reading order within a page

    # Pass 1: headings and their levels
    headings: dict[str, dict[str, Any]] = {}
    for b in items:
        if b["BlockType"] in HEADER_TYPES:
            title = doc.text(b)
            if title:
                headings[b["Id"]] = {"title": title, "height": doc.heading_height(b), "type": b["BlockType"]}
    assign_levels(list(headings.values()))

    if not doc_name:
        doc_name = next((h["title"] for h in headings.values() if h["type"] == "LAYOUT_TITLE"), "document")

    # Pass 2: walk in reading order and hang content under the current heading
    root = _new_node("ROOT", 0, 1)
    stack = [root]
    current: dict[str, Any] | None = None

    def target(page: int) -> dict[str, Any]:
        nonlocal current
        if current is None:  # content before the first heading
            current = _new_node("Front matter", 1, page)
            root["nodes"].append(current)
        current["_pages"].add(page)
        return current

    for b in items:
        t, page = b["BlockType"], b.get("Page", 1)

        if t in HEADER_TYPES:
            if b["Id"] not in headings:
                continue
            h = headings[b["Id"]]
            level = h["level"] or (stack[-1]["level"] + 1)
            while len(stack) > 1 and stack[-1]["level"] >= level:
                stack.pop()
            node = _new_node(h["title"], level, page)
            node["_confs"].append(doc.min_conf(b))
            stack[-1]["nodes"].append(node)
            stack.append(node)
            current = node

        elif t == "LAYOUT_TABLE":
            node = target(page)
            table = doc.table_for_layout(b)
            if table is not None:
                md, conf = doc.table_markdown(table)
                title = doc.table_title(table)
            else:  # no TABLE block found: keep the raw lines so nothing is lost
                md, conf, title = doc.text(b), doc.min_conf(b), None
            node["tables"].append({"page": page, "title": title, "markdown": md,
                                   "min_confidence": round(conf, 1) if conf is not None else None})
            node["_confs"].append(conf)

        elif t == "LAYOUT_FIGURE":
            node = target(page)
            node["figures"].append({"page": page, "bbox": bbox(b), "text": doc.text(b) or None})

        elif t == "LAYOUT_LIST":
            node = target(page)
            entries = [doc.text(c) for c in doc.children(b) if c["BlockType"].startswith("LAYOUT_")]
            text = "\n".join(f"- {e}" for e in entries if e) if entries else doc.text(b)
            if text:
                node["_paras"].append(text)
                node["_confs"].append(doc.min_conf(b))

        else:  # LAYOUT_TEXT, LAYOUT_KEY_VALUE, anything new Textract adds
            text = doc.text(b)
            if text:
                node = target(page)
                node["_paras"].append(text)
                node["_confs"].append(doc.min_conf(b))

    return {
        "doc_name": doc_name,
        "page_count": doc.page_count,
        "structure": _finalize(root["nodes"], [0], review_threshold),
    }


# --------------------------------------------------------------------------
# Loading Textract output
# --------------------------------------------------------------------------
def load_blocks_from_file(path: str) -> list[Block]:
    """Accepts one response {"Blocks": [...]}, a list of paged responses, or a bare list of blocks."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = [data]
    blocks: list[Block] = []
    for item in data:
        if isinstance(item, dict) and "Blocks" in item:
            blocks.extend(item["Blocks"])
        elif isinstance(item, dict) and "BlockType" in item:
            blocks.append(item)
    return blocks


def fetch_job_blocks(job_id: str, client: Any, poll_seconds: int = 5) -> list[Block]:
    """Wait for an async Textract job, then read every page of results (max 1000 blocks per call)."""
    while True:
        resp = client.get_document_analysis(JobId=job_id, MaxResults=1000)
        status = resp["JobStatus"]
        if status in ("SUCCEEDED", "PARTIAL_SUCCESS"):
            break
        if status == "FAILED":
            raise RuntimeError(f"Textract job failed: {resp.get('StatusMessage')}")
        time.sleep(poll_seconds)

    blocks = list(resp["Blocks"])
    token = resp.get("NextToken")
    while token:
        resp = client.get_document_analysis(JobId=job_id, MaxResults=1000, NextToken=token)
        blocks.extend(resp["Blocks"])
        token = resp.get("NextToken")
    return blocks


def run_textract_on_s3(s3_uri: str, client: Any, poll_seconds: int = 5) -> list[Block]:
    bucket, key = s3_uri.removeprefix("s3://").split("/", 1)
    job = client.start_document_analysis(
        DocumentLocation={"S3Object": {"Bucket": bucket, "Name": key}},
        FeatureTypes=["LAYOUT", "TABLES"],
    )
    return fetch_job_blocks(job["JobId"], client, poll_seconds)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Textract LAYOUT+TABLES output -> PageIndex-style JSON tree")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help="saved Textract JSON")
    src.add_argument("--s3", help="s3://bucket/key.pdf to run Textract on")
    src.add_argument("--job-id", help="existing async Textract job id")
    p.add_argument("-o", "--out", required=True, help="output tree JSON path")
    p.add_argument("--doc-name", help="name for the document (default: its title)")
    p.add_argument("--region", help="AWS region for Textract")
    p.add_argument("--save-raw", help="also save the raw Textract blocks here (audit trail)")
    p.add_argument("--review-threshold", type=float, default=REVIEW_THRESHOLD,
                   help="flag nodes whose lowest OCR confidence is below this (default 90)")
    args = p.parse_args()

    if args.file:
        blocks = load_blocks_from_file(args.file)
    else:
        import boto3  # only needed when calling AWS
        client = boto3.client("textract", region_name=args.region)
        blocks = run_textract_on_s3(args.s3, client) if args.s3 else fetch_job_blocks(args.job_id, client)

    if args.save_raw:
        Path(args.save_raw).write_text(json.dumps({"Blocks": blocks}))

    tree = build_tree(blocks, doc_name=args.doc_name, review_threshold=args.review_threshold)
    Path(args.out).write_text(json.dumps(tree, indent=2, ensure_ascii=False))
    print(f"Wrote {args.out}: {tree['page_count']} pages, {len(tree['structure'])} top-level nodes")


if __name__ == "__main__":
    main()
