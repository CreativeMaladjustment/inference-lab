#!/usr/bin/env python3
"""Urdu PDF -> English Markdown: pdf2image -> Surya OCR -> chunking -> NLLB-200 -> .md

Usage: python translate_urdu_pdf.py input.pdf [-o output.md]
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import platform
import statistics
import sys
import time
import traceback
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

# --- Device selection MUST happen before surya is imported (it reads TORCH_DEVICE). ---
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for unsupported MPS ops
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        os.environ["TORCH_DEVICE"] = "mps"  # tells Surya to use Metal too
        return torch.device("mps")
    print("WARNING: MPS not available; falling back to CPU (slow).", file=sys.stderr)
    os.environ["TORCH_DEVICE"] = "cpu"
    return torch.device("cpu")


DEVICE = get_device()

from pdf2image import convert_from_path  # noqa: E402
from tqdm import tqdm as _tqdm  # noqa: E402


def tqdm(*args, **kwargs):
    """tqdm writing to stdout (its default is stderr)."""
    kwargs.setdefault("file", sys.stdout)
    return _tqdm(*args, **kwargs)

SRC_LANG, TGT_LANG = "urd_Arab", "eng_Latn"
MODEL_NAME = "facebook/nllb-200-distilled-1.3B"


@dataclass
class Chunk:
    page: int      # 0-based page index
    para: int      # paragraph index within the page
    text: str


# ----------------------------------------------------------------- 1. PDF + OCR
def _render_pdfium(pdf_path: Path, first: int, last: int, dpi: int):
    """Render pages first..last (1-based) with pdfium, for pages poppler cannot supply."""
    try:
        import pypdfium2
    except ImportError as exc:
        raise RuntimeError(f"poppler could not render pages {first}-{last} of {pdf_path.name} and "
                           "pypdfium2 is not installed for the fallback") from exc
    doc = pypdfium2.PdfDocument(str(pdf_path))
    try:
        if last > len(doc):
            raise RuntimeError(f"{pdf_path.name}: page {last} requested but pdfium sees only {len(doc)}")
        return [doc[i - 1].render(scale=dpi / 72).to_pil().convert("RGB") for i in range(first, last + 1)]
    finally:
        doc.close()


def render_pages(pdf_path: Path, first: int, last: int, dpi: int):
    imgs = convert_from_path(str(pdf_path), dpi=dpi, first_page=first, last_page=last, fmt="png")
    if len(imgs) < last - first + 1:
        print(f"WARNING: poppler rendered {len(imgs)} of pages {first}-{last}; using pdfium instead",
              file=sys.stderr)
        imgs = _render_pdfium(pdf_path, first, last, dpi)
    return imgs


class LazyPages:
    """Page images rendered on demand, a slice at a time, so memory stays flat for big PDFs."""

    def __init__(self, pdf_path: Path, dpi: int, first: int, last: int):
        self.pdf_path, self.dpi, self.first, self.n = pdf_path, dpi, first, last - first + 1

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        start, stop, _ = idx.indices(self.n)
        return render_pages(self.pdf_path, self.first + start, self.first + stop - 1, self.dpi) \
            if stop > start else []


def pdf_to_images(pdf_path: Path, dpi: int, first: int | None, last: int | None, total: int | None = None):
    """Pages to OCR. With a known page count they are rendered lazily (a few at a time)."""
    if total is None:
        return convert_from_path(str(pdf_path), dpi=dpi, first_page=first, last_page=last, fmt="png")
    return LazyPages(pdf_path, dpi, first or 1, min(last, total) if last else total)


def pdf_page_count(pdf_path: Path) -> int | None:
    """Total pages: the larger of poppler's and pdfium's count (a PDF once showed 8 pages in
    poppler but 76 in Preview), or None if neither can read the file."""
    from pdf2image import pdfinfo_from_path

    counts = {}
    try:
        counts["poppler"] = int(pdfinfo_from_path(str(pdf_path))["Pages"])
    except Exception as exc:  # corrupt/encrypted PDF etc.; rendering will report the real error
        print(f"Could not read page count with poppler: {exc!r}", file=sys.stderr)
    try:
        import pypdfium2

        doc = pypdfium2.PdfDocument(str(pdf_path))
        counts["pdfium"] = len(doc)
        doc.close()
    except Exception:  # pypdfium2 missing or unreadable file: not an error on its own
        pass
    if not counts:
        return None
    if len(set(counts.values())) > 1:
        print(f"WARNING: page counts disagree for {pdf_path.name}: {counts}; using the larger. "
              "If pages are missing, re-save the PDF (Preview > File > Export as PDF).", file=sys.stderr)
    return max(counts.values())


def load_ocr():
    # NOTE: current Surya releases are multilingual and take no language argument;
    # Urdu is handled by the model itself. (Only Surya <=0.8 used langs=["ur"].)
    from surya.detection import DetectionPredictor
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor

    foundation = FoundationPredictor()
    return RecognitionPredictor(foundation), DetectionPredictor()


def lines_to_paragraphs(lines, gap_factor: float = 1.0) -> list[str]:
    """Group OCR lines into paragraphs by vertical gap (top-to-bottom reading order)."""
    items = []
    for ln in lines:
        text = (ln.text or "").strip()
        if text:
            x0, y0, x1, y1 = ln.bbox
            items.append((y0, y1, text))
    if not items:
        return []
    items.sort(key=lambda t: (t[0] + t[1]) / 2)
    heights = [b - a for a, b, _ in items if b > a]
    med_h = statistics.median(heights) if heights else 20
    paras, cur, prev_bottom = [], [items[0][2]], items[0][1]
    for y0, y1, text in items[1:]:
        if y0 - prev_bottom > gap_factor * med_h:  # larger-than-normal gap => new paragraph
            paras.append(" ".join(cur))
            cur = []
        cur.append(text)
        prev_bottom = max(prev_bottom, y1)
    paras.append(" ".join(cur))
    return paras


def ocr_pdf(images, ocr_batch: int, first_page: int = 1) -> list[list[str]]:
    """Returns pages -> paragraphs. Processes a few pages at a time to bound memory.

    Logs one line per page (via tqdm.write so the progress bar stays intact).
    """
    rec, det = load_ocr()
    pages: list[list[str]] = []
    with tqdm(total=len(images), desc="OCR (Surya)", unit="page") as bar:
        for i in range(0, len(images), ocr_batch):
            preds = rec(images[i:i + ocr_batch], det_predictor=det)
            for p in preds:
                paras = lines_to_paragraphs(p.text_lines)
                pages.append(paras)
                num = first_page + len(pages) - 1
                chars = sum(len(x) for x in paras)
                note = "" if paras else "  (no text detected)"
                _tqdm.write(f"  OCR page {num}: {len(p.text_lines)} lines, "
                            f"{len(paras)} paragraphs, {chars} chars{note}", file=sys.stdout)
                bar.update(1)
            if DEVICE.type == "mps":
                torch.mps.empty_cache()
    return pages


# ----------------------------------------------------------------- 2. Chunking
def make_splitter(chunk_size: int, overlap: int = 0):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,  # keep 0: overlap would duplicate text in the translation
        # paragraph -> line -> Urdu full stop/question mark -> Latin punct -> Arabic comma -> word
        separators=["\n\n", "\n", "۔", "؟", "!", ".", "?", "،", " ", ""],
        keep_separator="end",
    )


def build_chunks(pages: list[list[str]], chunk_size: int) -> list[Chunk]:
    splitter = make_splitter(chunk_size)
    chunks: list[Chunk] = []
    for pi, paras in enumerate(pages):
        for qi, para in enumerate(paras):
            for piece in splitter.split_text(para):
                if piece.strip():
                    chunks.append(Chunk(pi, qi, piece.strip()))
    return chunks


# ----------------------------------------------------------------- 3. Translation
def load_translator(fp16: bool):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME, dtype=torch.float16 if fp16 else torch.float32
    ).to(DEVICE).eval()
    return tok, model


@torch.inference_mode()
def translate_chunks(chunks: list[Chunk], tok, model, batch_size: int,
                     max_input_tokens: int, num_beams: int) -> list[str]:
    out = [""] * len(chunks)
    # Sort by length so batches have little padding; restore order via index.
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i].text))
    bos = tok.convert_tokens_to_ids(TGT_LANG)
    with tqdm(total=len(chunks), desc="Translating (NLLB)", unit="chunk") as bar:
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = tok([chunks[i].text for i in idx], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_input_tokens).to(DEVICE)
            gen = model.generate(
                **enc,
                forced_bos_token_id=bos,
                num_beams=num_beams,
                max_new_tokens=int(enc["input_ids"].shape[1] * 1.6) + 16,
                no_repeat_ngram_size=4,
            )
            for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                out[i] = text.strip()
            bar.update(len(idx))
            if DEVICE.type == "mps":
                torch.mps.empty_cache()
    return out


# ----------------------------------------------------------------- 4. Reassembly
def assemble_markdown(num_pages: int, first_page: int, chunks: list[Chunk],
                      translations: list[str], source_name: str) -> str:
    # (page, para) -> joined chunk translations, in original order
    paras: dict[tuple[int, int], list[str]] = {}
    for c, t in zip(chunks, translations):
        paras.setdefault((c.page, c.para), []).append(t)

    parts = [f"# Translation of {source_name}\n"]
    for p in range(num_pages):
        parts.append(f"## Page {first_page + p} of {source_name}")
        keys = sorted(k for k in paras if k[0] == p)
        if keys:
            parts.extend(" ".join(paras[k]) for k in keys)
        else:
            parts.append("*[No text detected on this page]*")
        if p < num_pages - 1:
            parts.append("---")
    return "\n\n".join(parts) + "\n"


# ----------------------------------------------------------------- 5. Markdown -> PDF
PDF_CSS = """
@page { size: A4; margin: 2.2cm; @bottom-center { content: counter(page); font: 9pt sans-serif; color: #666; } }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 11pt; line-height: 1.5; }
h1 { font-size: 18pt; margin: 0 0 1em; }
h2 { font-size: 11pt; font-family: sans-serif; color: #555; border-bottom: 1px solid #bbb;
     padding-bottom: 2pt; margin: 0 0 1em; }
p { margin: 0 0 0.8em; text-align: left; }
hr { border: 0; height: 0; margin: 0; page-break-after: always; }  /* '---' = new PDF page */
"""


def markdown_to_pdf(md_path: Path, pdf_path: Path) -> None:
    """Render the translated Markdown to PDF; each source page starts a new PDF page."""
    try:
        import markdown
        from weasyprint import CSS, HTML
    except ImportError as exc:
        raise RuntimeError(f"--to-pdf needs 'markdown' and 'weasyprint' ({exc}); "
                           "run: pip install -r requirements.txt") from exc
    except OSError as exc:  # weasyprint can't find pango/glib
        raise RuntimeError(
            f"WeasyPrint could not load its system libraries ({exc}). On macOS run "
            "`brew install pango` and retry with "
            "DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib") from exc

    text = md_path.read_text(encoding="utf-8")
    text = text.replace("&", "&amp;").replace("<", "&lt;")  # treat translated text as text, not HTML
    body = markdown.markdown(text)
    html = (f"<!doctype html><html><head><meta charset='utf-8'><title>{md_path.stem}</title>"
            f"</head><body>{body}</body></html>")
    HTML(string=html).write_pdf(str(pdf_path), stylesheets=[CSS(string=PDF_CSS)])


# ----------------------------------------------------------------- CLI
def parse_args():
    ap = argparse.ArgumentParser(description="Translate an Urdu PDF to English Markdown.")
    ap.add_argument("pdf", type=Path, help="A PDF file, or a directory of PDFs")
    ap.add_argument("-o", "--output", type=Path,
                    help="Output .md for a single PDF (default: <pdf name>.en.md next to the PDF)")
    ap.add_argument("--output-dir", type=Path,
                    help="Write <pdf name>.en.md files here instead of next to each PDF")
    ap.add_argument("--dpi", type=int, default=200, help="Render DPI (default 200)")
    ap.add_argument("--first-page", type=int, help="1-based first page")
    ap.add_argument("--last-page", type=int, help="1-based last page")
    ap.add_argument("--ocr-batch", type=int, default=2, help="Pages per OCR batch")
    ap.add_argument("--chunk-size", type=int, default=400, help="Max chars per chunk")
    ap.add_argument("--batch-size", type=int, default=4, help="Chunks per translation batch")
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--max-input-tokens", type=int, default=256)
    ap.add_argument("--fp16", action="store_true", help="float16 model (less RAM; may be less stable on MPS)")
    ap.add_argument("--to-pdf", action="store_true",
                    help="Also render the Markdown to <pdf name>.en.pdf (needs weasyprint + pango)")
    ap.add_argument("--log-file", type=Path,
                    help="Log file (default: urdu_translate-<timestamp>.log in the output folder)")
    ap.add_argument("--save-ocr", action="store_true",
                    help="Cache OCR text as <pdf name>.ocr.json beside the output (reused if present)")
    return ap.parse_args()


# ----------------------------------------------------------------- logging
class _Tee:
    """Copies everything written to stdout/stderr into the log file.

    Console output is passed through untouched. In the log, tqdm's carriage-return
    redraws are collapsed so each progress bar appears once (its final state).
    """

    def __init__(self, stream, logfile, tag: str):
        self.stream, self.logfile, self.tag, self._buf = stream, logfile, tag, ""

    def write(self, data):
        n = self.stream.write(data)
        self._buf += data
        *lines, self._buf = self._buf.split("\n")
        for ln in lines:
            self._emit(ln)
        return n

    def _emit(self, line):
        line = line.rsplit("\r", 1)[-1]
        if line.strip():
            self.logfile.write(f"{datetime.now():%H:%M:%S} [{self.tag}] {line}\n")
            self.logfile.flush()

    def flush(self):
        self.stream.flush()

    def finish(self):
        if self._buf:
            self._emit(self._buf)
            self._buf = ""

    def __getattr__(self, name):  # isatty(), encoding, ... so tqdm etc. behave normally
        return getattr(self.stream, name)


def _versions() -> str:
    from importlib import metadata

    out = []
    for pkg in ("torch", "transformers", "surya-ocr", "pdf2image", "Pillow", "sentencepiece",
                "tokenizers", "langchain-text-splitters", "tqdm"):
        try:
            out.append(f"{pkg}={metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            out.append(f"{pkg}=NOT INSTALLED")
    return ", ".join(out)


def default_log_path(a) -> Path:
    folder = a.output_dir or (a.pdf if a.pdf.is_dir() else a.pdf.parent)
    return folder / f"urdu_translate-{datetime.now():%Y%m%d-%H%M%S}.log"


def start_logging(path: Path, a):
    """Mirror stdout+stderr into `path` and dump an environment header. Returns a stop() callable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    logfile = open(path, "w", encoding="utf-8", buffering=1)
    faulthandler.enable(file=logfile)  # native crashes (e.g. MPS segfault) leave a traceback
    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(out, logfile, "out"), _Tee(err, logfile, "err")
    header = [
        f"started: {datetime.now().isoformat(timespec='seconds')}",
        f"command: {' '.join(sys.argv)}",
        f"python: {sys.version.split()[0]} on {platform.platform()} ({platform.machine()})",
        f"device: {DEVICE}; mps_available={torch.backends.mps.is_available()} "
        f"mps_built={torch.backends.mps.is_built()}; "
        f"PYTORCH_ENABLE_MPS_FALLBACK={os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')}",
        f"packages: {_versions()}",
        f"args: {vars(a)}",
    ]
    logfile.write("\n".join(header) + "\n" + "=" * 70 + "\n")

    def stop():
        sys.stdout.finish()
        sys.stderr.finish()
        sys.stdout, sys.stderr = out, err
        faulthandler.disable()
        logfile.close()

    return stop


def find_pdfs(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() == ".pdf")
    return [path]


def output_path_for(pdf: Path, a) -> Path:
    if a.output and not a.pdf.is_dir():
        return a.output
    folder = a.output_dir or pdf.parent
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{pdf.stem}.en.md"  # book.pdf -> book.en.md


def ocr_meta_path(cache: Path) -> Path:
    return cache.with_name(cache.name[:-len(".json")] + ".meta.json")   # X.ocr.json -> X.ocr.meta.json


def load_ocr_cache(cache: Path, pdf: Path, first: int, expected: int | None):
    """Cached OCR pages, or None (with the reason printed) if the cache doesn't match this run."""
    pages = json.loads(cache.read_text(encoding="utf-8"))
    meta_path = ocr_meta_path(cache)
    problems = []
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("pdf_size") != pdf.stat().st_size:
            problems.append("the PDF has changed since the cache was written")
        if meta.get("first_page") != first:
            problems.append(f"it starts at page {meta.get('first_page')}, this run starts at {first}")
    if expected is not None and len(pages) != expected:
        problems.append(f"it has {len(pages)} pages, this run needs {expected}")
    if problems:
        print(f"Ignoring OCR cache {cache.name} ({'; '.join(problems)}); running OCR again.")
        return None
    return pages


def process_pdf(pdf: Path, out: Path, a, translator) -> None:
    cache = out.with_name(f"{pdf.stem}.ocr.json") if a.save_ocr else None
    total = pdf_page_count(pdf)
    first = a.first_page or 1
    last = min(a.last_page, total) if (a.last_page and total) else total
    expected = (last - first + 1) if last else None
    pages = load_ocr_cache(cache, pdf, first, expected) if cache and cache.exists() else None
    if pages is not None:
        print(f"Loaded cached OCR: {len(pages)} pages")
    else:
        print(f"PDF has {total if total is not None else 'an unknown number of'} pages"
              + (f"; processing pages {first}-{last}" if (a.first_page or a.last_page) and last else ""))
        images = pdf_to_images(pdf, a.dpi, a.first_page, a.last_page, total)
        print(f"{len(images)} pages to OCR at {a.dpi} DPI (rendered a few at a time)")
        if expected is not None and len(images) != expected:
            print(f"WARNING: expected {expected} pages but rendered {len(images)}", file=sys.stderr)
        pages = ocr_pdf(images, a.ocr_batch, a.first_page or 1)
        del images
        if cache:
            cache.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
            ocr_meta_path(cache).write_text(json.dumps(
                {"pdf_size": pdf.stat().st_size, "first_page": first, "last_page": last,
                 "pages": len(pages)}), encoding="utf-8")

    chunks = build_chunks(pages, a.chunk_size)
    print(f"{len(chunks)} chunks from {len(pages)} pages")
    tok, model = translator()
    translations = translate_chunks(chunks, tok, model, a.batch_size, a.max_input_tokens, a.beams)
    out.write_text(
        assemble_markdown(len(pages), a.first_page or 1, chunks, translations, pdf.name),
        encoding="utf-8")
    print(f"Wrote {out}")
    if a.to_pdf:
        pdf_out = out.with_suffix(".pdf")  # book.en.md -> book.en.pdf
        markdown_to_pdf(out, pdf_out)
        print(f"Wrote {pdf_out}")


def main():
    a = parse_args()
    a.pdf = a.pdf.expanduser()
    if not a.pdf.exists():
        sys.exit(f"Not found: {a.pdf}")
    pdfs = find_pdfs(a.pdf)
    if not pdfs:
        sys.exit(f"No PDFs in {a.pdf}")

    log_path = (a.log_file or default_log_path(a)).expanduser()
    stop_logging = start_logging(log_path, a)
    failed: list[str] = []
    try:
        print(f"Log file: {log_path}")
        print(f"Device: {DEVICE}; {len(pdfs)} PDF(s)")

        loaded = []  # load the 1.3B model once, only when first needed

        def translator():
            if not loaded:
                loaded.append(load_translator(a.fp16))
            return loaded[0]

        for pdf in pdfs:
            print(f"\n=== {pdf.name} ===")
            t0 = time.time()
            try:
                process_pdf(pdf, output_path_for(pdf, a), a, translator)
                print(f"Finished {pdf.name} in {time.time() - t0:.0f}s")
            except KeyboardInterrupt:
                print("Interrupted by user.", file=sys.stderr)
                failed.append(f"{pdf.name} (interrupted)")
                break
            except Exception:  # keep going: one bad PDF shouldn't abort the batch
                print(f"FAILED {pdf.name} after {time.time() - t0:.0f}s:\n{traceback.format_exc()}",
                      file=sys.stderr)
                failed.append(pdf.name)

        print(f"\nSummary: {len(pdfs) - len(failed)} succeeded, {len(failed)} failed"
              + (f": {', '.join(failed)}" if failed else ""))
        print(f"Log file: {log_path}")
    finally:
        stop_logging()
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
