#!/usr/bin/env python3
"""Urdu PDF -> Urdu transcription + English translation with Gemini (Batch API, 50% price).

Standalone alternative to translate_urdu_pdf.py (which stays the local/offline fallback).
Needs no torch/Surya/NLLB. One request per page image returns both the Urdu text and its
English translation, so the results also feed word_stats.py unchanged.

Workflow (the Batch API is asynchronous: jobs usually finish within 24 h, expire after 48 h):

  export GEMINI_API_KEY=...                      # paid-tier key from Google AI Studio
  python gemini_urdu_batch.py pilot  book.pdf --pages 3,60 --models gemini-4-neon,gemini-4-carbon
  python gemini_urdu_batch.py submit book.pdf --nastaliq-pages 41-76 [--dry-run]
  python gemini_urdu_batch.py status book.pdf [--wait]
  python gemini_urdu_batch.py collect book.pdf [--to-pdf]
  python gemini_urdu_batch.py retry   book.pdf               # re-run weak/failed pages on a stronger model
  python gemini_urdu_batch.py collect book.pdf

Everything for one PDF lives in <output dir>/<pdf name>.gemini/ ; outputs are written beside it:
<name>.gemini.ocr.json, <name>.gemini.en.md, <name>.gemini.review.csv (and <name>.gemini.en.pdf
with --to-pdf). The ".gemini" part keeps them from overwriting the local pipeline's
<name>.ocr.json / <name>.en.md.
A log file gemini_urdu-<timestamp>.log is written to the output dir for troubleshooting.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import logging
import os
import platform
import re
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

log = logging.getLogger("gemini_urdu")

# ----------------------------------------------------------------------------- config
# Defaults follow Google's pricing/thinking docs as read on 2026-12-04; override with flags.
STYLE_DEFAULTS = {
    "naskh": dict(model="gemini-3.8-flash", thinking="low", resolution="high"),
    "nastaliq": dict(model="gemini-4-neon", thinking="high", resolution="ultra_high"),
}
RETRY_DEFAULTS = dict(model="gemini-4-carbon", thinking="high", resolution="ultra_high")
RESOLUTIONS = {
    "low": "MEDIA_RESOLUTION_LOW", "medium": "MEDIA_RESOLUTION_MEDIUM",
    "high": "MEDIA_RESOLUTION_HIGH", "ultra_high": "MEDIA_RESOLUTION_ULTRA_HIGH",
}
# thinking_level values each model accepts (Google "thinking" doc). Used only to fail early.
THINKING_SUPPORT = {
    "gemini-4-carbon": {"low", "medium", "high"},
    "gemini-4-argon": {"low", "medium", "high"},
    "gemini-4-neon": {"low", "medium", "high", "xhigh"},
    "gemini-4-hydrogen": {"low", "medium", "high", "xhigh"},
    "gemini-3.8-flash": {"low", "medium", "high"},
    "gemini-3.6-flash": {"minimal", "low", "medium", "high"},
    "gemini-3.5-flash-lite": {"minimal", "low", "medium", "high"},
}
SUCCESS_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
TERMINAL_STATES = SUCCESS_STATES | {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
BLOCK_TYPES = ["heading", "paragraph", "verse", "footnote", "caption", "table", "header",
               "footer", "page_number", "other"]
FURNITURE = {"header", "footer", "page_number"}  # running heads etc.; dropped unless --keep-furniture

SYSTEM_PROMPT = """You are an expert reader of printed Urdu books (including Arabic-script \
palaeography) and a careful translator into English. You receive ONE page image from a book.

Do two things and return them as JSON matching the schema:
1. TRANSCRIBE the page in Urdu script, exactly as printed. Do not modernise, normalise or \
correct spelling. Keep diacritics (zer, zabar, pesh, shadda, etc.) where they are printed. \
Quoted Arabic or Persian is transcribed as printed. Never invent text: if a word or part of \
a word cannot be read, write [illegible] in its place.
2. TRANSLATE each block into clear, faithful English. Transliterate proper names with the \
standard English spelling (e.g. Sir Syed Ahmad Khan). Translate Quranic or Arabic quotations \
by meaning and say so in brackets, e.g. "[Arabic quotation] ...". Do not summarise or omit.

Reading order is right-to-left and top-to-bottom; for multiple columns read the rightmost \
column first. Split the page into blocks in reading order. Use block types: heading, \
paragraph, verse (one block per couplet or line group of poetry), footnote, caption, table, \
header / footer / page_number (running heads and page furniture, kept separate from the body), \
other. "urdu" holds the transcription of that block and "english" its translation.
Also report page_style_observed, a confidence from 1 (barely legible, many guesses) to 5 \
(clear, certain), and short notes on anything uncertain, damaged or ambiguous."""

STYLE_HINTS = {
    "naskh": "This page is expected to be typeset (Naskh-style type): regular baseline, "
             "separate clear letterforms.",
    "nastaliq": "This page is expected to be calligraphic Nastaliq, probably lithographed "
                "(hand-written by a scribe, then printed): letters slope diagonally, words "
                "stack from upper right to lower left, ligatures overlap, ink may bleed and "
                "the dots (nuqte) can be faint or merged. Use the surrounding words to "
                "disambiguate similar letters, but never guess silently: mark unreadable "
                "words [illegible] and lower your confidence.",
}

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "page_style_observed": {
            "type": "string",
            "enum": ["naskh_typeset", "nastaliq_calligraphic", "nastaliq_lithograph",
                     "mixed", "other"],
        },
        "confidence": {"type": "integer"},
        "notes": {"type": "string"},
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": BLOCK_TYPES},
                    "urdu": {"type": "string"},
                    "english": {"type": "string"},
                },
                "required": ["type", "urdu", "english"],
            },
        },
    },
    "required": ["page_style_observed", "confidence", "notes", "blocks"],
}


@dataclass
class StyleCfg:
    model: str
    thinking: str
    resolution: str  # key of RESOLUTIONS


# ----------------------------------------------------------------------------- helpers
def parse_pages(spec: str | None, total: int | None = None) -> list[int]:
    """'1-3,7,10-' -> [1,2,3,7,10,...,total]. 1-based PDF page numbers."""
    if not spec:
        return []
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d*))?", part)
        if not m:
            raise ValueError(f"Bad page spec {part!r} (use e.g. 1-5,9,12-)")
        a = int(m.group(1))
        if m.group(2) is None:
            b = a
        elif m.group(2) == "":
            if total is None:
                raise ValueError(f"Open-ended range {part!r} needs a known page count")
            b = total
        else:
            b = int(m.group(2))
        if a < 1 or b < a:
            raise ValueError(f"Bad page range {part!r}")
        out.update(range(a, b + 1))
    if total is not None:
        bad = sorted(p for p in out if p > total)
        if bad:
            raise ValueError(f"Pages {bad[:5]} are beyond the PDF's {total} pages")
    return sorted(out)


def check_thinking(model: str, level: str) -> None:
    ok = THINKING_SUPPORT.get(model)
    if ok is not None and level not in ok:
        raise SystemExit(f"{model} does not support thinking level {level!r} "
                         f"(supported: {', '.join(sorted(ok))})")


def style_cfg(args, style: str) -> StyleCfg:
    d = STYLE_DEFAULTS[style]
    cfg = StyleCfg(model=getattr(args, f"{style}_model") or d["model"],
                   thinking=getattr(args, f"{style}_thinking") or d["thinking"],
                   resolution=getattr(args, f"{style}_resolution") or d["resolution"])
    check_thinking(cfg.model, cfg.thinking)
    return cfg


def page_key(page: int) -> str:
    return f"p{page:04d}"


def key_page(key: str) -> int:
    return int(key.lstrip("p"))


def pdf_page_count(pdf: Path) -> int:
    from pdf2image import pdfinfo_from_path

    n = int(pdfinfo_from_path(str(pdf))["Pages"])
    try:  # cross-check with a second PDF engine: poppler once under-counted a PDF
        import pypdfium2

        n2 = len(pypdfium2.PdfDocument(str(pdf)))
        if n2 != n:
            log.warning("Page count mismatch for %s: poppler=%s pdfium=%s; using the larger. "
                        "Re-save the PDF (e.g. Preview > Export as PDF) if pages are missing.",
                        pdf.name, n, n2)
            n = max(n, n2)
    except Exception:  # pypdfium2 missing or unreadable: poppler's count stands
        pass
    return n


def render_pdfium(pdf: Path, page: int, dpi: int):
    """Render one page with pdfium (used when poppler cannot supply the page)."""
    try:
        import pypdfium2
    except ImportError as exc:
        raise RuntimeError(f"Poppler could not render page {page} of {pdf.name} and pypdfium2 is not "
                           "installed for the fallback (pip install pypdfium2).") from exc
    doc = pypdfium2.PdfDocument(str(pdf))
    try:
        if page > len(doc):
            raise RuntimeError(f"{pdf.name} has no page {page} (pdfium sees {len(doc)} pages)")
        return doc[page - 1].render(scale=dpi / 72).to_pil()
    finally:
        doc.close()


def render_page(pdf: Path, page: int, dpi: int, fmt: str, quality: int) -> tuple[bytes, str]:
    from pdf2image import convert_from_path

    imgs = convert_from_path(str(pdf), dpi=dpi, first_page=page, last_page=page)
    if imgs:
        img = imgs[0]
    else:  # poppler's page tree has fewer pages than pdfium's (see pdf_page_count)
        log.warning("poppler returned no image for page %d; rendering it with pdfium", page)
        img = render_pdfium(pdf, page, dpi)
    buf = io.BytesIO()
    if fmt == "png":
        img.convert("RGB").save(buf, "PNG", optimize=True)
        return buf.getvalue(), "image/png"
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue(), "image/jpeg"


def build_request(image: bytes, mime: str, style: str, page: int, cfg: StyleCfg) -> dict:
    """One GenerateContentRequest (REST/JSON form) for one page."""
    return {
        "contents": [{"role": "user", "parts": [
            {"inlineData": {"mimeType": mime, "data": base64.b64encode(image).decode("ascii")},
             "mediaResolution": {"level": RESOLUTIONS[cfg.resolution]}},
            {"text": f"{STYLE_HINTS[style]}\nThis is page {page} of the PDF. "
                     "Return the JSON described in your instructions."},
        ]}],
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": RESPONSE_SCHEMA,
            "thinkingConfig": {"thinkingLevel": cfg.thinking.upper()},
        },
    }


def make_client():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY (create a key in Google AI Studio on a billing-enabled "
                         "project). Don't paste it into chat or commit it.")
    from google import genai

    return genai.Client(api_key=key)


def with_retries(fn, what: str, tries: int = 4):
    """Retry transient failures. Never used for batch creation (not idempotent)."""
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:
            if i == tries - 1:
                raise
            wait = 2 ** (i + 1)
            log.warning("%s failed (%r); retrying in %ss", what, exc, wait)
            time.sleep(wait)


# ----------------------------------------------------------------------------- state
def workdir_for(pdf: Path, out_dir: Path | None) -> Path:
    return (out_dir or pdf.parent) / f"{pdf.stem}.gemini"


def load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def find_workdirs(inputs: list[Path], out_dir: Path | None) -> list[tuple[Path, Path | None]]:
    """-> [(workdir, pdf or None)] for PDFs, folders of PDFs, or .gemini folders."""
    found = []
    for p in inputs:
        p = p.expanduser()
        if p.is_dir() and p.name.endswith(".gemini"):
            found.append((p, None))
        elif p.is_dir():
            found += [(workdir_for(f, out_dir), f) for f in sorted(p.glob("*.pdf"))
                      if workdir_for(f, out_dir).exists()]
        elif p.is_file():
            found.append((workdir_for(p, out_dir), p))
        else:
            raise SystemExit(f"Not found: {p}")
    found = [(w, f) for w, f in found if (w / "state.json").exists()]
    if not found:
        raise SystemExit("No submitted jobs found (run `submit` first, or check --output-dir).")
    return found


def find_pdfs(inputs: list[Path]) -> list[Path]:
    pdfs: list[Path] = []
    for p in inputs:
        p = p.expanduser()
        if p.is_dir():
            pdfs += sorted(p.glob("*.pdf"))
        elif p.is_file():
            pdfs.append(p)
        else:
            raise SystemExit(f"Not found: {p}")
    if not pdfs:
        raise SystemExit("No PDFs found.")
    return pdfs


# ----------------------------------------------------------------------------- submit / retry
def style_map(total: int, args) -> dict[int, str]:
    nast = set(parse_pages(args.nastaliq_pages, total))
    nask = set(parse_pages(args.naskh_pages, total))
    both = nast & nask
    if both:
        raise SystemExit(f"Pages in both --naskh-pages and --nastaliq-pages: {sorted(both)[:10]}")
    return {p: ("nastaliq" if p in nast else "naskh" if p in nask else args.default_style)
            for p in range(1, total + 1)}


def submit_group(client, pdf: Path, work: Path, state: dict, pages: list[int], style: str,
                 cfg: StyleCfg, attempt: int, args, render=None) -> None:
    """Render `pages`, write a JSONL file, upload it, create ONE batch job, record it in state."""
    from google.genai import types

    render = render or render_page
    step = args.max_pages_per_job
    already = sum(1 for j in state["jobs"] if j["style"] == style and j["attempt"] == attempt)
    for i, start in enumerate(range(0, len(pages), step)):
        n = already + i + 1          # unique per style+attempt, also when a submit is resumed
        chunk = pages[start:start + step]
        tag = f"{style}-a{attempt}-{n}"
        jsonl = work / f"requests-{tag}.jsonl"
        with open(jsonl, "w", encoding="utf-8") as f:
            for i, p in enumerate(chunk, 1):
                img, mime = render(pdf, p, args.dpi, args.format, args.jpeg_quality)
                f.write(json.dumps({"key": page_key(p),
                                    "request": build_request(img, mime, style, p, cfg)}) + "\n")
                log.info("  rendered page %d (%d/%d, %.0f KB)", p, i, len(chunk), len(img) / 1024)
        size = jsonl.stat().st_size
        if size > 1.9 * 1024 ** 3:
            raise SystemExit(f"{jsonl.name} is {size / 1e9:.2f} GB; the limit is 2 GB. "
                             "Lower --max-pages-per-job, --dpi or use --format jpeg.")
        display = f"{pdf.stem[:40]}-{tag}"
        up = with_retries(lambda: client.files.upload(
            file=str(jsonl),
            config=types.UploadFileConfig(display_name=display, mime_type="jsonl")), "upload")
        job = client.batches.create(model=cfg.model, src=up.name,
                                    config={"display_name": display})  # not retried: not idempotent
        state["jobs"].append({"name": job.name, "display_name": display, "model": cfg.model,
                              "style": style, "attempt": attempt, "thinking": cfg.thinking,
                              "resolution": cfg.resolution, "pages": chunk, "jsonl": jsonl.name,
                              "input_file": up.name, "state": job.state.name, "collected": False})
        save_json(work / "state.json", state)  # saved right after creation: never lose a job id
        log.info("Created job %s (%s, %d pages, %.1f MB) state=%s", job.name, cfg.model,
                 len(chunk), size / 1e6, job.state.name)


def cmd_submit(args, client_factory=make_client) -> None:
    client = None
    created = skipped = 0
    for pdf in find_pdfs(args.inputs):
        work = workdir_for(pdf, args.output_dir)
        state = load_json(work / "state.json", None)
        has_jobs = bool(state and state.get("jobs"))   # an empty state (failed first attempt) is not "submitted"
        total = pdf_page_count(pdf)
        log.info("=== %s: PDF has %d pages", pdf.name, total)
        smap = style_map(total, args)
        selected = [p for p in range(args.first_page or 1, (args.last_page or total) + 1)
                    if p in smap]
        groups = {s: [p for p in selected if smap[p] == s] for s in ("naskh", "nastaliq")}
        attempt = 1
        if has_jobs and not args.force:
            covered = {p for j in state["jobs"] for p in j["pages"]}
            groups = {s: [p for p in pg if p not in covered] for s, pg in groups.items()}
            if not any(groups.values()):
                log.error("%s: every selected page already has a batch job (%d job(s)). Use "
                          "`status`/`collect`/`retry`, or --force to submit them again (NEW paid jobs).",
                          pdf.name, len(state["jobs"]))
                skipped += 1
                continue
            log.warning("%s: resuming an earlier submit: pages that already have jobs are skipped",
                        pdf.name)
        elif has_jobs:   # --force: keep the old job ids, add new jobs as a later attempt
            attempt = max(j["attempt"] for j in state["jobs"]) + 1
            log.warning("--force: adding NEW paid jobs as attempt %d; existing jobs are kept", attempt)
        cfgs = {s: style_cfg(args, s) for s in groups if groups[s]}
        for s, pg in groups.items():
            if pg:
                log.info("Plan: %-8s %3d page(s) -> %s, thinking=%s, resolution=%s (pages %s)",
                         s, len(pg), cfgs[s].model, cfgs[s].thinking, cfgs[s].resolution,
                         summarize_pages(pg))
        if args.dry_run:
            continue
        work.mkdir(parents=True, exist_ok=True)
        if not has_jobs:
            # Not written to disk until the first job exists (submit_group saves it), so a failure
            # before that leaves nothing behind that could block a re-run.
            state = {"pdf": str(pdf.resolve()), "total_pages": total,
                     "created": datetime.now().isoformat(timespec="seconds"), "jobs": []}
        before = len(state["jobs"])
        client = client or client_factory()
        for s, pg in groups.items():
            if pg:
                submit_group(client, pdf, work, state, pg, s, cfgs[s], attempt, args)
        created += len(state["jobs"]) - before
    if args.dry_run:
        return
    if created:
        log.info("Submitted %d job(s). Check with: python gemini_urdu_batch.py status <pdf or folder> [--wait]",
                 created)
    else:
        log.warning("No new jobs were created.")
        if skipped:
            raise SystemExit(1)


def summarize_pages(pages: list[int]) -> str:
    runs, start, prev = [], None, None
    for p in pages + [None]:
        if start is None:
            start = prev = p
        elif p is not None and p == prev + 1:
            prev = p
        else:
            runs.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = p
    return ",".join(runs)


def needs_retry(entry: dict | None, min_conf: int) -> bool:
    if not entry or not entry.get("ok"):
        return True
    # A page with no blocks is fine if the model was confident it is blank (cover, blank verso).
    return entry["data"].get("confidence", 0) <= min_conf


def cmd_retry(args, client_factory=make_client) -> None:
    client = None
    for work, pdf in find_workdirs(args.inputs, args.output_dir):
        state = load_json(work / "state.json", {})
        pdf = Path(state["pdf"])
        store = load_json(work / "pages.json", {})
        if args.pages:
            pages = parse_pages(args.pages, state["total_pages"])
        else:
            submitted = {p for j in state["jobs"] for p in j["pages"]}
            pages = [p for p in sorted(submitted)
                     if needs_retry(store.get(str(p)), args.min_confidence)]
            pending = {p for j in state["jobs"] if not j["collected"] and j["state"] not in TERMINAL_STATES
                       for p in j["pages"]}
            pages = [p for p in pages if p not in pending]  # still in flight: not a failure yet
        if not pages:
            log.info("%s: nothing to retry", work.name)
            continue
        cfg = StyleCfg(args.model or RETRY_DEFAULTS["model"],
                       args.thinking or RETRY_DEFAULTS["thinking"],
                       args.resolution or RETRY_DEFAULTS["resolution"])
        check_thinking(cfg.model, cfg.thinking)
        attempt = max([j["attempt"] for j in state["jobs"]], default=0) + 1
        log.info("=== %s: retry %d page(s) (%s) on %s, thinking=%s, attempt %d",
                 work.name, len(pages), summarize_pages(pages), cfg.model, cfg.thinking, attempt)
        if args.dry_run:
            continue
        client = client or client_factory()
        smap = {}
        for p in pages:  # keep each page's original style hint
            smap[p] = next((j["style"] for j in state["jobs"] if p in j["pages"]), "naskh")
        for style in ("naskh", "nastaliq"):
            sub = [p for p in pages if smap[p] == style]
            if sub:
                submit_group(client, pdf, work, state, sub, style, cfg, attempt, args)


# ----------------------------------------------------------------------------- status / collect
def refresh_jobs(client, state: dict) -> None:
    for j in state["jobs"]:
        if j["state"] in TERMINAL_STATES:
            continue
        bj = with_retries(lambda j=j: client.batches.get(name=j["name"]), "batches.get")
        j["state"] = bj.state.name


def cmd_status(args, client_factory=make_client) -> None:
    client = client_factory()
    while True:
        all_done = True
        for work, _ in find_workdirs(args.inputs, args.output_dir):
            state = load_json(work / "state.json", {})
            refresh_jobs(client, state)
            save_json(work / "state.json", state)
            log.info("=== %s", work.name)
            for j in state["jobs"]:
                log.info("  %-42s %-28s %-24s %3d pages  %s", j["name"], j["state"], j["model"],
                         len(j["pages"]), "collected" if j["collected"] else "")
                all_done &= j["state"] in TERMINAL_STATES
        if not args.wait or all_done:
            break
        log.info("Not finished; checking again in %ds (Ctrl+C to stop; jobs keep running)",
                 args.interval)
        time.sleep(args.interval)


def extract_text(response: dict) -> tuple[str, str | None]:
    cands = response.get("candidates") or []
    if not cands:
        raise ValueError(f"no candidates (promptFeedback={response.get('promptFeedback')})")
    cand = cands[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return text, cand.get("finishReason")


def parse_model_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    data = json.loads(t)
    if not isinstance(data, dict) or not isinstance(data.get("blocks"), list):
        raise ValueError("JSON has no 'blocks' list")
    blocks = []
    for b in data["blocks"]:
        if not isinstance(b, dict):
            continue
        typ = b.get("type") if b.get("type") in BLOCK_TYPES else "other"
        blocks.append({"type": typ, "urdu": str(b.get("urdu", "")).strip(),
                       "english": str(b.get("english", "")).strip()})
    try:
        conf = int(data.get("confidence", 0))
    except (TypeError, ValueError):
        conf = 0
    return {"page_style_observed": str(data.get("page_style_observed", "")), "confidence": conf,
            "notes": str(data.get("notes", "")), "blocks": blocks}


def parse_result_line(line: str) -> dict:
    """One line of a batch result file -> {key, ok, error, data, finish, usage, raw}."""
    obj = json.loads(line)
    if not isinstance(obj, dict) or not re.fullmatch(r"p\d+", str(obj.get("key"))):
        raise ValueError(f"result line has no valid page key: {line[:120]!r}")
    rec = {"key": obj.get("key"), "ok": False, "error": None, "data": None, "finish": None,
           "usage": {}, "raw": None}
    if obj.get("error"):
        rec["error"] = f"request error: {json.dumps(obj['error'], ensure_ascii=False)[:500]}"
        return rec
    resp = obj.get("response") or {}
    rec["usage"] = resp.get("usageMetadata") or {}
    try:
        text, rec["finish"] = extract_text(resp)
        rec["raw"] = text
        if rec["finish"] not in (None, "STOP"):
            raise ValueError(f"finishReason={rec['finish']} (output cut off or blocked)")
        rec["data"] = parse_model_json(text)
        rec["ok"] = True
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def merge_result(store: dict, job: dict, rec: dict, work: Path) -> None:
    page = key_page(rec["key"])
    entry = {"page": page, "model": job["model"], "style_requested": job["style"],
             "attempt": job["attempt"], "ok": rec["ok"], "error": rec["error"],
             "finish": rec["finish"], "data": rec["data"], "usage": rec["usage"]}
    if not rec["ok"] and rec.get("raw"):
        raw = work / "raw"
        raw.mkdir(exist_ok=True)
        (raw / f"{page_key(page)}.a{job['attempt']}.txt").write_text(rec["raw"], encoding="utf-8")
    old = store.get(str(page))
    # a failed retry never overwrites an earlier good result
    if old and old.get("ok") and not entry["ok"]:
        return
    store[str(page)] = entry


def collect_job(client, work: Path, job: dict, store: dict) -> None:
    bj = with_retries(lambda: client.batches.get(name=job["name"]), "batches.get")
    job["state"] = bj.state.name
    if job["state"] not in SUCCESS_STATES:
        if job["state"] in TERMINAL_STATES:
            err = getattr(bj, "error", None)
            log.error("Job %s ended as %s %s", job["name"], job["state"], err or "")
        else:
            log.info("Job %s not finished yet (%s)", job["name"], job["state"])
        return
    dest = getattr(bj, "dest", None)
    if not (dest and getattr(dest, "file_name", None)):
        log.error("Job %s succeeded but has no result file", job["name"])
        return
    content = with_retries(lambda: client.files.download(file=dest.file_name), "download")
    text = content.decode("utf-8") if isinstance(content, bytes) else str(content)
    (work / f"results-{job['display_name']}.jsonl").write_text(text, encoding="utf-8")
    n_ok = n_bad = 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = parse_result_line(line)
            merge_result(store, job, rec, work)
        except Exception as exc:   # one unreadable line must not block the rest of the job
            log.error("  result line %d is unreadable (%r); skipped. The page will show as missing "
                      "and `retry` will pick it up.", lineno, exc)
            n_bad += 1
            continue
        n_ok += rec["ok"]
        n_bad += not rec["ok"]
        if not rec["ok"]:
            log.warning("  page %s failed: %s", rec["key"], rec["error"])
    job["collected"] = True
    log.info("Collected %s: %d ok, %d failed", job["name"], n_ok, n_bad)


def render_markdown(store: dict, total: int, source: str, keep_furniture: bool) -> str:
    parts = [f"# Translation of {source}\n"]
    for p in range(1, total + 1):
        parts.append(f"## Page {p} of {source}")
        e = store.get(str(p))
        if not e or not e.get("ok"):
            parts.append("*[No result for this page: not processed or failed; see the review CSV]*")
        else:
            body = [b for b in e["data"]["blocks"] if keep_furniture or b["type"] not in FURNITURE]
            body = [b for b in body if b["english"]]
            if not body:
                parts.append("*[No text detected on this page]*")
            for b in body:
                t = b["english"]
                if b["type"] == "heading":
                    parts.append(f"### {t}")
                elif b["type"] == "verse":
                    parts.append("\n".join(f"> {ln}" for ln in t.splitlines() if ln.strip()))
                elif b["type"] == "footnote":
                    parts.append(f"*{t}*")
                else:
                    parts.append(t)
        if p < total:
            parts.append("---")
    return "\n\n".join(parts) + "\n"


def ocr_pages(store: dict, total: int, keep_furniture: bool) -> list[list[str]]:
    """Same shape as translate_urdu_pdf's *.ocr.json: pages -> paragraphs (Urdu), for word_stats.py."""
    pages = []
    for p in range(1, total + 1):
        e = store.get(str(p))
        if not e or not e.get("ok"):
            pages.append([])
            continue
        pages.append([b["urdu"] for b in e["data"]["blocks"]
                      if b["urdu"] and (keep_furniture or b["type"] not in FURNITURE)])
    return pages


REVIEW_FIELDS = ["page", "style_requested", "style_observed", "model", "attempt", "ok", "confidence",
                 "finish", "error", "notes", "prompt_tokens", "output_tokens", "thought_tokens"]


def write_review(path: Path, store: dict, total: int, min_conf: int) -> int:
    flagged = 0
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(REVIEW_FIELDS + ["needs_review"])
        for p in range(1, total + 1):
            e = store.get(str(p))
            if not e:
                w.writerow([p] + [""] * (len(REVIEW_FIELDS) - 1) + ["yes (missing)"])
                flagged += 1
                continue
            d, u = e.get("data") or {}, e.get("usage") or {}
            weak = needs_retry(e, min_conf)
            flagged += weak
            w.writerow([p, e["style_requested"], d.get("page_style_observed", ""), e["model"],
                        e["attempt"], e["ok"], d.get("confidence", ""), e.get("finish") or "",
                        e.get("error") or "", d.get("notes", ""), u.get("promptTokenCount", ""),
                        u.get("candidatesTokenCount", ""), u.get("thoughtsTokenCount", ""),
                        "yes" if weak else ""])
    return flagged


PDF_CSS = """
@page { size: A4; margin: 2.2cm; @bottom-center { content: counter(page); font: 9pt sans-serif; color: #666; } }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 11pt; line-height: 1.5; }
h1 { font-size: 18pt; } h2 { font-size: 11pt; font-family: sans-serif; color: #555;
 border-bottom: 1px solid #bbb; padding-bottom: 2pt; }
h3 { font-size: 12pt; } blockquote { margin: 0 0 0.8em 1.2em; font-style: italic; }
hr { border: 0; height: 0; margin: 0; page-break-after: always; }
"""


def markdown_to_pdf(md_path: Path, pdf_path: Path) -> None:
    import markdown
    from weasyprint import CSS, HTML

    text = md_path.read_text(encoding="utf-8").replace("&", "&amp;").replace("<", "&lt;")
    html = (f"<!doctype html><html><head><meta charset='utf-8'><title>{md_path.stem}</title></head>"
            f"<body>{markdown.markdown(text)}</body></html>")
    HTML(string=html).write_pdf(str(pdf_path), stylesheets=[CSS(string=PDF_CSS)])


def cmd_collect(args, client_factory=make_client) -> None:
    client = client_factory()
    for work, _ in find_workdirs(args.inputs, args.output_dir):
        state = load_json(work / "state.json", {})
        store = load_json(work / "pages.json", {})
        for job in state["jobs"]:
            if not job["collected"]:
                collect_job(client, work, job, store)
        save_json(work / "state.json", state)
        save_json(work / "pages.json", store)
        stem, total = work.name[:-len(".gemini")], state["total_pages"]
        if not store:
            log.warning("%s: no results collected yet; no output files written (run `status`)", stem)
            continue
        out = work.parent
        base = f"{stem}.gemini"   # never the local pipeline's <stem>.ocr.json / <stem>.en.md
        save_json(out / f"{base}.ocr.json", ocr_pages(store, total, args.keep_furniture))
        md = out / f"{base}.en.md"
        md.write_text(render_markdown(store, total, Path(state["pdf"]).name, args.keep_furniture),
                      encoding="utf-8")
        flagged = write_review(out / f"{base}.review.csv", store, total, args.min_confidence)
        done = sum(1 for e in store.values() if e.get("ok"))
        log.info("%s: %d/%d pages ok; %d flagged for review. Wrote %s.ocr.json, %s.en.md, %s.review.csv",
                 stem, done, total, flagged, base, base, base)
        if flagged:
            log.info("Re-run weak pages on a stronger model: python gemini_urdu_batch.py retry %s", stem)
        if args.to_pdf:
            markdown_to_pdf(md, md.with_suffix(".pdf"))
            log.info("Wrote %s", md.with_suffix(".pdf").name)
        usage = [e.get("usage") or {} for e in store.values()]
        log.info("Tokens so far (all attempts of the latest results): prompt=%d output=%d thinking=%d",
                 sum(u.get("promptTokenCount", 0) for u in usage),
                 sum(u.get("candidatesTokenCount", 0) for u in usage),
                 sum(u.get("thoughtsTokenCount", 0) for u in usage))


# ----------------------------------------------------------------------------- pilot (synchronous)
def cmd_pilot(args, client_factory=make_client, render=None) -> None:
    """Run a few pages on several models right now (standard price, no batching) to compare them."""
    from google.genai import types

    render = render or render_page
    pdf = find_pdfs([args.inputs[0]])[0]
    total = pdf_page_count(pdf)
    pages = parse_pages(args.pages, total)
    smap = style_map(total, args)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        check_thinking(m, args.thinking)
    client = client_factory()
    out_dir = args.output_dir or pdf.parent
    out = out_dir / f"{pdf.stem}.pilot.md"
    lines = [f"# Pilot: {pdf.name}\n", f"Models: {', '.join(models)}; thinking={args.thinking}; "
             f"resolution={args.resolution}\n"]
    for p in pages:
        img, mime = render(pdf, p, args.dpi, args.format, args.jpeg_quality)
        lines.append(f"\n## Page {p} (requested style: {smap[p]})\n")
        for m in models:
            cfg = StyleCfg(m, args.thinking, args.resolution)
            req = build_request(img, mime, smap[p], p, cfg)
            t0 = time.time()
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents=[types.Content.model_validate(c) for c in req["contents"]],
                    config=types.GenerateContentConfig.model_validate(
                        {**req["generationConfig"], "systemInstruction": req["systemInstruction"]}))
                data = parse_model_json(resp.text)
                um = resp.usage_metadata
                tok = (f"prompt={getattr(um, 'prompt_token_count', '?')} "
                       f"output={getattr(um, 'candidates_token_count', '?')} "
                       f"thinking={getattr(um, 'thoughts_token_count', '?')}")
            except Exception as exc:
                log.error("pilot page %d on %s failed: %r", p, m, exc)
                lines.append(f"### {m}\n\nFAILED: {exc!r}\n")
                continue
            log.info("page %d %s: %.0fs, confidence %s, %s", p, m, time.time() - t0,
                     data["confidence"], tok)
            lines.append(f"### {m}  (confidence {data['confidence']}, {time.time() - t0:.0f}s, {tok})\n")
            if data["notes"]:
                lines.append(f"*Model notes: {data['notes']}*\n")
            for b in data["blocks"]:
                lines.append(f"**[{b['type']}]**\n\n{b['urdu']}\n\n> {b['english']}\n")
    out.write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote %s: open it and compare the models page by page against the PDF.", out)


# ----------------------------------------------------------------------------- CLI / logging
def setup_logging(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"gemini_urdu-{datetime.now():%Y%m%d-%H%M%S}.log"
    log.setLevel(logging.DEBUG)
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    log.addHandler(ch)
    log.propagate = False
    from importlib import metadata

    def ver(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "NOT INSTALLED"

    log.debug("command: %s", " ".join(sys.argv))
    log.debug("python %s on %s; google-genai=%s pdf2image=%s Pillow=%s",
              sys.version.split()[0], platform.platform(), ver("google-genai"), ver("pdf2image"),
              ver("Pillow"))
    log.info("Log file: %s", path)
    return path


def add_style_args(ap) -> None:
    ap.add_argument("--nastaliq-pages", help="PDF pages that are calligraphic Nastaliq, e.g. 41-76")
    ap.add_argument("--naskh-pages", help="PDF pages that are typeset Naskh (default for the rest)")
    ap.add_argument("--default-style", choices=["naskh", "nastaliq"], default="naskh",
                    help="Style for pages not listed (default naskh)")
    for s, d in STYLE_DEFAULTS.items():
        ap.add_argument(f"--{s}-model", help=f"default {d['model']}")
        ap.add_argument(f"--{s}-thinking", help=f"thinking level, default {d['thinking']}")
        ap.add_argument(f"--{s}-resolution", choices=list(RESOLUTIONS), help=f"default {d['resolution']}")


def add_render_args(ap) -> None:
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--format", choices=["jpeg", "png"], default="jpeg")
    ap.add_argument("--jpeg-quality", type=int, default=95)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Urdu PDF -> Urdu text + English via the Gemini Batch API.")
    ap.add_argument("--output-dir", type=Path, help="Where outputs, work folders and the log go "
                    "(default: next to each PDF)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("submit", help="Render pages and create batch jobs")
    s.add_argument("inputs", nargs="+", type=Path)
    add_style_args(s)
    add_render_args(s)
    s.add_argument("--first-page", type=int)
    s.add_argument("--last-page", type=int)
    s.add_argument("--max-pages-per-job", type=int, default=100)
    s.add_argument("--dry-run", action="store_true", help="Show the plan; render and submit nothing")
    s.add_argument("--force", action="store_true", help="Submit again even if jobs already exist")

    s = sub.add_parser("status", help="Show job states")
    s.add_argument("inputs", nargs="+", type=Path)
    s.add_argument("--wait", action="store_true", help="Keep polling until all jobs finish")
    s.add_argument("--interval", type=int, default=120, help="Seconds between polls (default 120)")

    s = sub.add_parser("collect", help="Download finished jobs and write the outputs")
    s.add_argument("inputs", nargs="+", type=Path)
    s.add_argument("--to-pdf", action="store_true", help="Also render <name>.en.pdf (weasyprint + pango)")
    s.add_argument("--keep-furniture", action="store_true", help="Keep running heads / page numbers")
    s.add_argument("--min-confidence", type=int, default=2,
                   help="Pages at or below this self-rated confidence (1-5) are flagged (default 2)")

    s = sub.add_parser("retry", help="Resubmit failed / low-confidence pages on a stronger model")
    s.add_argument("inputs", nargs="+", type=Path)
    s.add_argument("--pages", help="Explicit pages instead of auto-selecting weak ones")
    s.add_argument("--model", help=f"default {RETRY_DEFAULTS['model']}")
    s.add_argument("--thinking", help=f"default {RETRY_DEFAULTS['thinking']}")
    s.add_argument("--resolution", choices=list(RESOLUTIONS), help=f"default {RETRY_DEFAULTS['resolution']}")
    s.add_argument("--min-confidence", type=int, default=2)
    s.add_argument("--max-pages-per-job", type=int, default=100)
    add_render_args(s)
    s.add_argument("--dry-run", action="store_true")

    s = sub.add_parser("pilot", help="Synchronous test of a few pages on several models")
    s.add_argument("inputs", nargs=1, type=Path)
    s.add_argument("--pages", required=True, help="e.g. 3,45")
    s.add_argument("--models", required=True, help="comma-separated, e.g. gemini-4-neon,gemini-4-carbon")
    s.add_argument("--thinking", default="high")
    s.add_argument("--resolution", choices=list(RESOLUTIONS), default="ultra_high")
    s.add_argument("--nastaliq-pages")
    s.add_argument("--naskh-pages")
    s.add_argument("--default-style", choices=["naskh", "nastaliq"], default="naskh")
    add_render_args(s)
    return ap.parse_args(argv)


def main(argv=None, client_factory=make_client) -> None:
    args = parse_args(argv)
    first = args.inputs[0].expanduser()
    out_dir = args.output_dir or (first if first.is_dir() and not first.name.endswith(".gemini")
                                  else first.parent)
    setup_logging(out_dir)
    cmds = {"submit": cmd_submit, "status": cmd_status, "collect": cmd_collect,
            "retry": cmd_retry, "pilot": cmd_pilot}
    try:
        cmds[args.cmd](args, client_factory=client_factory)
    except SystemExit:
        raise
    except Exception:
        log.error("FAILED:\n%s", traceback.format_exc())
        raise SystemExit(1)


if __name__ == "__main__":
    main()
