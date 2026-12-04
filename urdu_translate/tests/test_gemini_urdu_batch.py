"""Tests with a fake Gemini client: no network, no API key, no billing."""
import base64
import csv
import json
from types import SimpleNamespace as NS

import pytest

import gemini_urdu_batch as g

pytest.importorskip("google.genai")
from google.genai import types  # noqa: E402


# ------------------------------------------------------------------ pure helpers
def test_parse_pages():
    assert g.parse_pages("1-3,7,10-", 12) == [1, 2, 3, 7, 10, 11, 12]
    assert g.parse_pages(None) == [] and g.parse_pages("") == []
    with pytest.raises(ValueError):
        g.parse_pages("5-2")
    with pytest.raises(ValueError):
        g.parse_pages("abc")
    with pytest.raises(ValueError):
        g.parse_pages("3,99", 10)
    with pytest.raises(ValueError):
        g.parse_pages("3-")          # open-ended without a known page count


def test_summarize_pages():
    assert g.summarize_pages([1, 2, 3, 7, 9, 10]) == "1-3,7,9-10"


def test_thinking_levels_checked_against_docs_table():
    g.check_thinking("gemini-4-neon", "xhigh")
    g.check_thinking("gemini-3.5-flash-lite", "minimal")
    g.check_thinking("some-future-model", "whatever")          # unknown model: not blocked
    for model, level in [("gemini-3.8-flash", "minimal"), ("gemini-4-carbon", "xhigh"),
                         ("gemini-4-neon", "minimal")]:
        with pytest.raises(SystemExit):
            g.check_thinking(model, level)


def args(**kw):
    base = dict(nastaliq_pages=None, naskh_pages=None, default_style="naskh")
    return NS(**{**base, **kw})


def test_style_map():
    m = g.style_map(6, args(nastaliq_pages="4-6", naskh_pages="1"))
    assert [m[p] for p in range(1, 7)] == ["naskh", "naskh", "naskh", "nastaliq", "nastaliq", "nastaliq"]
    assert g.style_map(2, args(default_style="nastaliq"))[1] == "nastaliq"
    with pytest.raises(SystemExit):
        g.style_map(5, args(nastaliq_pages="2-3", naskh_pages="3"))


def test_request_shape_is_valid_for_the_sdk():
    cfg = g.StyleCfg("gemini-4-neon", "high", "ultra_high")
    req = g.build_request(b"\xff\xd8fakejpeg", "image/jpeg", "nastaliq", 7, cfg)
    json.dumps(req)                                            # serialisable
    contents = [types.Content.model_validate(c) for c in req["contents"]]
    part = contents[0].parts[0]
    assert part.inline_data.data == b"\xff\xd8fakejpeg" and part.inline_data.mime_type == "image/jpeg"
    assert part.media_resolution.level.name == "MEDIA_RESOLUTION_ULTRA_HIGH"
    conf = types.GenerateContentConfig.model_validate(
        {**req["generationConfig"], "systemInstruction": req["systemInstruction"]})
    assert conf.thinking_config.thinking_level.name == "HIGH"
    assert conf.response_mime_type == "application/json"
    assert conf.response_json_schema["required"][-1] == "blocks"
    assert "Nastaliq" in req["contents"][0]["parts"][1]["text"] and "page 7" in req["contents"][0]["parts"][1]["text"]
    assert base64.b64decode(req["contents"][0]["parts"][0]["inlineData"]["data"]).startswith(b"\xff\xd8")


# ------------------------------------------------------------------ result parsing
def good_data(conf=4, blocks=None):
    return {"page_style_observed": "naskh_typeset", "confidence": conf, "notes": "",
            "blocks": blocks or [{"type": "paragraph", "urdu": "اردو متن", "english": "Urdu text"}]}


def result_line(key, data=None, finish="STOP", text=None, error=None, parts=None):
    if error:
        return json.dumps({"key": key, "error": error})
    parts = parts or [{"text": text if text is not None else json.dumps(data or good_data(), ensure_ascii=False)}]
    return json.dumps({"key": key, "response": {
        "candidates": [{"content": {"parts": parts}, "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 2300, "candidatesTokenCount": 900, "thoughtsTokenCount": 1500}}},
        ensure_ascii=False)


def test_parse_result_ok_fenced_and_thought_parts():
    r = g.parse_result_line(result_line("p0001"))
    assert r["ok"] and r["data"]["blocks"][0]["english"] == "Urdu text" and r["usage"]["thoughtsTokenCount"] == 1500
    fenced = g.parse_result_line(result_line("p0002", text="```json\n" + json.dumps(good_data()) + "\n```"))
    assert fenced["ok"]
    with_thought = g.parse_result_line(result_line("p0003", parts=[
        {"text": "thinking out loud", "thought": True}, {"text": json.dumps(good_data())}]))
    assert with_thought["ok"]


def test_parse_result_failures():
    assert "request error" in g.parse_result_line(result_line("p1", error={"code": 500, "message": "boom"}))["error"]
    cut = g.parse_result_line(result_line("p2", text='{"blocks": [', finish="MAX_TOKENS"))
    assert not cut["ok"] and "MAX_TOKENS" in cut["error"] and cut["raw"] == '{"blocks": ['
    assert not g.parse_result_line(result_line("p3", text="not json at all"))["ok"]
    assert not g.parse_result_line(result_line("p4", text='{"foo": 1}'))["ok"]
    blocked = g.parse_result_line(json.dumps({"key": "p5", "response": {"promptFeedback": {"blockReason": "OTHER"}}}))
    assert not blocked["ok"] and "no candidates" in blocked["error"]


def test_unknown_block_type_becomes_other_and_bad_confidence_is_zero():
    d = g.parse_model_json(json.dumps({"confidence": "high", "blocks": [{"type": "weird", "urdu": "x", "english": "y"}]}))
    assert d["blocks"][0]["type"] == "other" and d["confidence"] == 0


def test_failed_retry_never_overwrites_good_result(tmp_path):
    store = {}
    job1 = {"model": "m1", "style": "naskh", "attempt": 1}
    job2 = {"model": "m2", "style": "naskh", "attempt": 2}
    g.merge_result(store, job1, g.parse_result_line(result_line("p0003")), tmp_path)
    g.merge_result(store, job2, g.parse_result_line(result_line("p0003", text="garbage")), tmp_path)
    assert store["3"]["ok"] and store["3"]["model"] == "m1"
    assert (tmp_path / "raw" / "p0003.a2.txt").read_text() == "garbage"      # raw text kept for debugging
    g.merge_result(store, job2, g.parse_result_line(result_line("p0003", good_data(5))), tmp_path)
    assert store["3"]["model"] == "m2" and store["3"]["data"]["confidence"] == 5


# ------------------------------------------------------------------ fake client + full flow
class FakeClient:
    def __init__(self, results_for=None, final_state="JOB_STATE_SUCCEEDED"):
        self.created, self.uploads, self.results_for = [], {}, results_for
        self.final_state, self.calls = final_state, []
        self.files = NS(upload=self._upload, download=self._download)
        self.batches = NS(create=self._create, get=self._get)
        self.models = NS(generate_content=self._generate)

    def _upload(self, file, config):
        name = f"files/in{len(self.uploads) + 1}"
        self.uploads[name] = [json.loads(ln) for ln in open(file, encoding="utf-8")]
        assert config.mime_type == "jsonl"
        return NS(name=name)

    def _create(self, model, src, config):
        job = NS(name=f"batches/job{len(self.created) + 1}", state=NS(name="JOB_STATE_PENDING"))
        self.created.append({"name": job.name, "model": model, "src": src, "config": config})
        return job

    def _get(self, name):
        rec = next(c for c in self.created if c["name"] == name)
        return NS(name=name, state=NS(name=self.final_state), dest=NS(file_name=f"out/{name}"), error=None, _rec=rec)

    def _download(self, file):
        name = file.split("/", 1)[1]
        rec = next(c for c in self.created if c["name"] == name)
        keys = [r["key"] for r in self.uploads[rec["src"]]]
        return "\n".join(self.results_for(rec["model"], keys)).encode("utf-8")

    def _generate(self, model, contents, config):
        self.calls.append((model, contents, config))
        return NS(text=json.dumps(good_data(5, [{"type": "paragraph", "urdu": f"از {model}", "english": f"by {model}"}])),
                  usage_metadata=NS(prompt_token_count=10, candidates_token_count=20, thoughts_token_count=5))


@pytest.fixture
def book(tmp_path, monkeypatch):
    pdf = tmp_path / "Book One.pdf"
    pdf.write_bytes(b"%PDF stub")
    monkeypatch.setattr(g, "pdf_page_count", lambda p: 4)
    monkeypatch.setattr(g, "render_page", lambda pdf, page, dpi, fmt, q: (f"IMG{page}".encode(), "image/jpeg"))
    return pdf


def run(argv, client=None):
    g.main(argv, client_factory=lambda: client or pytest.fail("API client must not be created"))


def test_dry_run_touches_nothing_and_needs_no_key(book, tmp_path, capsys):
    run(["submit", str(book), "--nastaliq-pages", "3-4", "--dry-run"])
    out = capsys.readouterr().out
    assert "gemini-3.8-flash" in out and "gemini-4-neon" in out and "pages 1-2" in out
    assert not (tmp_path / "Book One.gemini").exists()
    assert list(tmp_path.glob("gemini_urdu-*.log"))


def test_submit_creates_one_job_per_style_and_refuses_double_submit(book, tmp_path):
    c = FakeClient()
    run(["submit", str(book), "--nastaliq-pages", "3-4"], c)
    assert [(j["model"]) for j in c.created] == ["gemini-3.8-flash", "gemini-4-neon"]
    lines = c.uploads["files/in2"]
    assert [ln["key"] for ln in lines] == ["p0003", "p0004"]
    part = lines[0]["request"]["contents"][0]["parts"][0]
    assert base64.b64decode(part["inlineData"]["data"]) == b"IMG3"
    assert part["mediaResolution"]["level"] == "MEDIA_RESOLUTION_ULTRA_HIGH"
    assert lines[0]["request"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH"
    st = json.loads((tmp_path / "Book One.gemini" / "state.json").read_text())
    assert [j["pages"] for j in st["jobs"]] == [[1, 2], [3, 4]] and st["total_pages"] == 4
    with pytest.raises(SystemExit):                      # second submit: nothing new to do, exit 1
        run(["submit", str(book)], c)
    assert len(c.created) == 2


def test_submit_rejects_unsupported_thinking_level_before_spending(book):
    with pytest.raises(SystemExit):
        run(["submit", str(book), "--naskh-thinking", "minimal"], FakeClient())


def test_max_pages_per_job_splits_jobs(book):
    c = FakeClient()
    run(["submit", str(book), "--max-pages-per-job", "3"], c)
    assert [len(u) for u in c.uploads.values()] == [3, 1]


def results(model, keys):
    out = []
    for k in keys:
        n = int(k[1:])
        if n == 1:   # clean page with page furniture and verse
            out.append(result_line(k, good_data(5, [
                {"type": "header", "urdu": "سرورق", "english": "Running head"},
                {"type": "heading", "urdu": "باب", "english": "Chapter"},
                {"type": "paragraph", "urdu": "متن ایک", "english": "Text one"},
                {"type": "verse", "urdu": "شعر", "english": "line a\nline b"},
                {"type": "page_number", "urdu": "۱", "english": "1"}])))
        elif n == 2:  # low confidence
            out.append(result_line(k, good_data(1)))
        elif n == 3:  # request error
            out.append(result_line(k, error={"code": 13, "message": "internal"}))
        # page 4 intentionally absent from the result file
    return out


def test_collect_writes_outputs_and_flags_weak_pages(book, tmp_path):
    c = FakeClient(results_for=results)
    run(["submit", str(book)], c)
    run(["status", str(book)], c)
    run(["collect", str(book), "--min-confidence", "2"], c)
    ocr = json.loads((tmp_path / "Book One.gemini.ocr.json").read_text(encoding="utf-8"))
    assert ocr == [["باب", "متن ایک", "شعر"], ["اردو متن"], [], []]          # furniture dropped, shape = word_stats input
    md = (tmp_path / "Book One.gemini.en.md").read_text(encoding="utf-8")
    assert "## Page 1 of Book One.pdf" in md and "### Chapter" in md and "> line a\n> line b" in md
    assert "Running head" not in md and md.count("\n---\n") == 3 and md.count("No result for this page") == 2
    rows = list(csv.DictReader((tmp_path / "Book One.gemini.review.csv").read_text(encoding="utf-8-sig").splitlines()))
    assert [r["needs_review"] for r in rows] == ["", "yes", "yes", "yes (missing)"]
    assert rows[0]["prompt_tokens"] == "2300" and rows[2]["error"].startswith("request error")
    assert (tmp_path / "Book One.gemini" / "results-Book One-naskh-a1-1.jsonl").exists()
    # collecting twice does not download again
    n = len(c.created)
    run(["collect", str(book)], c)
    assert len(c.created) == n


def test_collect_before_jobs_finish_changes_nothing(book, tmp_path):
    c = FakeClient(results_for=results, final_state="JOB_STATE_RUNNING")
    run(["submit", str(book)], c)
    run(["collect", str(book)], c)
    st = json.loads((tmp_path / "Book One.gemini" / "state.json").read_text())
    assert st["jobs"][0]["collected"] is False and st["jobs"][0]["state"] == "JOB_STATE_RUNNING"
    assert not (tmp_path / "Book One.gemini.en.md").exists()       # nothing collected: nothing written


def test_retry_resubmits_only_weak_pages_on_stronger_model(book, tmp_path):
    c = FakeClient(results_for=results)
    run(["submit", str(book)], c)
    run(["collect", str(book)], c)
    n = len(c.created)

    def better(model, keys):
        return [result_line(k, good_data(5, [{"type": "paragraph", "urdu": f"درست {k}", "english": f"fixed {k}"}]))
                for k in keys]

    c.results_for = lambda model, keys: [ln for ln in results(model, keys)] if model == "gemini-3.8-flash" else better(model, keys)
    run(["retry", str(book)], c)
    assert len(c.created) == n + 1 and c.created[-1]["model"] == "gemini-4-carbon"
    assert [ln["key"] for ln in c.uploads[c.created[-1]["src"]]] == ["p0002", "p0003", "p0004"]
    assert c.uploads[c.created[-1]["src"]][0]["request"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH"
    run(["collect", str(book)], c)
    md = (tmp_path / "Book One.gemini.en.md").read_text(encoding="utf-8")
    assert "fixed p0002" in md and "fixed p0004" in md and "Text one" in md      # page 1 kept from the first run
    assert "No result for this page" not in md
    rows = list(csv.DictReader((tmp_path / "Book One.gemini.review.csv").read_text(encoding="utf-8-sig").splitlines()))
    assert rows[1]["model"] == "gemini-4-carbon" and rows[1]["attempt"] == "2" and rows[0]["model"] == "gemini-3.8-flash"
    run(["retry", str(book), "--dry-run"], c)
    assert len(c.created) == n + 1


def test_retry_with_nothing_to_do(book):
    c = FakeClient(results_for=lambda m, keys: [result_line(k) for k in keys])
    run(["submit", str(book)], c)
    run(["collect", str(book)], c)
    n = len(c.created)
    run(["retry", str(book)], c)
    assert len(c.created) == n


def test_pilot_compares_models_side_by_side(book, tmp_path):
    c = FakeClient()
    run(["pilot", str(book), "--pages", "2,3", "--models", "gemini-4-neon,gemini-4-carbon", "--nastaliq-pages", "3"], c)
    assert [call[0] for call in c.calls] == ["gemini-4-neon", "gemini-4-carbon"] * 2
    md = (tmp_path / "Book One.pilot.md").read_text(encoding="utf-8")
    assert "## Page 3 (requested style: nastaliq)" in md and "by gemini-4-carbon" in md and "thinking=5" in md


def test_pilot_records_a_failing_model_and_continues(book, tmp_path):
    c = FakeClient()
    orig = c._generate

    def flaky(model, contents, config):
        if model == "bad-model":
            raise RuntimeError("404 model not found")
        return orig(model, contents, config)

    c.models.generate_content = flaky
    run(["pilot", str(book), "--pages", "1", "--models", "bad-model,gemini-4-neon"], c)
    md = (tmp_path / "Book One.pilot.md").read_text(encoding="utf-8")
    assert "FAILED" in md and "by gemini-4-neon" in md


def test_unexpected_error_is_logged_with_traceback(book, tmp_path):
    c = FakeClient()
    c.files.upload = lambda **kw: (_ for _ in ()).throw(RuntimeError("upload exploded"))
    monkey_sleep = g.time.sleep
    g.time.sleep = lambda s: None
    try:
        with pytest.raises(SystemExit):
            run(["submit", str(book)], c)
    finally:
        g.time.sleep = monkey_sleep
    log = next(tmp_path.glob("gemini_urdu-*.log")).read_text(encoding="utf-8")
    assert "FAILED" in log and "upload exploded" in log and "Traceback" in log


def test_missing_api_key_message(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        g.make_client()
    assert "GEMINI_API_KEY" in str(e.value)


def test_markdown_pdf_conversion_with_weasyprint(tmp_path):
    pytest.importorskip("weasyprint")
    md = tmp_path / "x.en.md"
    md.write_text("# T\n\n## Page 1 of x.pdf\n\nHello <b>&</b> ā\n\n---\n\n## Page 2 of x.pdf\n\nBye\n", encoding="utf-8")
    g.markdown_to_pdf(md, md.with_suffix(".pdf"))
    assert md.with_suffix(".pdf").read_bytes().startswith(b"%PDF")


# ------------------------------------------------------------------ review fixes
def test_failed_submit_leaves_no_state_and_can_be_rerun(book, tmp_path, monkeypatch):
    def boom(pdf, page, *a):
        if page == 2:
            raise RuntimeError("render exploded")
        return f"IMG{page}".encode(), "image/jpeg"

    monkeypatch.setattr(g, "render_page", boom)
    with pytest.raises(SystemExit):
        run(["submit", str(book)], FakeClient())
    assert not (tmp_path / "Book One.gemini" / "state.json").exists()
    monkeypatch.setattr(g, "render_page", lambda pdf, page, dpi, fmt, q: (f"IMG{page}".encode(), "image/jpeg"))
    c = FakeClient()
    run(["submit", str(book)], c)                         # no --force needed
    assert len(c.created) == 1


def test_submit_resumes_after_partial_failure_without_duplicating_jobs(book, tmp_path, monkeypatch):
    c = FakeClient()
    good_upload = c._upload
    calls = {"n": 0}

    def flaky_upload(file, config):
        calls["n"] += 1
        if calls["n"] >= 2:                                # the Nastaliq group's upload keeps failing
            raise RuntimeError("network down")
        return good_upload(file, config)

    c.files.upload = flaky_upload
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit):
        run(["submit", str(book), "--nastaliq-pages", "3-4"], c)
    st = json.loads((tmp_path / "Book One.gemini" / "state.json").read_text())
    assert [j["model"] for j in st["jobs"]] == ["gemini-3.8-flash"]      # the created job id was kept
    c.files.upload = good_upload
    run(["submit", str(book), "--nastaliq-pages", "3-4"], c)             # resume: only the missing group
    assert [j["model"] for j in c.created] == ["gemini-3.8-flash", "gemini-4-neon"]
    st = json.loads((tmp_path / "Book One.gemini" / "state.json").read_text())
    assert [j["pages"] for j in st["jobs"]] == [[1, 2], [3, 4]]


def test_resumed_jobs_get_unique_names(book, tmp_path):
    c = FakeClient()
    run(["submit", str(book), "--max-pages-per-job", "2", "--last-page", "2"], c)
    run(["submit", str(book), "--max-pages-per-job", "2"], c)        # resumes with pages 3-4
    st = json.loads((tmp_path / "Book One.gemini" / "state.json").read_text())
    names = [j["display_name"] for j in st["jobs"]]
    assert len(set(names)) == len(names) == 2 and len({j["jsonl"] for j in st["jobs"]}) == 2


def test_force_keeps_old_jobs_and_adds_a_later_attempt(book, tmp_path):
    c = FakeClient()
    run(["submit", str(book)], c)
    run(["submit", str(book), "--force"], c)
    st = json.loads((tmp_path / "Book One.gemini" / "state.json").read_text())
    assert [j["attempt"] for j in st["jobs"]] == [1, 2] and len(c.created) == 2


def test_gemini_outputs_do_not_clobber_local_pipeline_outputs(book, tmp_path):
    local_md, local_ocr = tmp_path / "Book One.en.md", tmp_path / "Book One.ocr.json"
    local_md.write_text("LOCAL TRANSLATION", encoding="utf-8")
    local_ocr.write_text('[["surya"]]', encoding="utf-8")
    c = FakeClient(results_for=results)
    run(["submit", str(book)], c)
    run(["collect", str(book)], c)
    assert local_md.read_text(encoding="utf-8") == "LOCAL TRANSLATION"
    assert local_ocr.read_text(encoding="utf-8") == '[["surya"]]'
    assert (tmp_path / "Book One.gemini.en.md").exists() and (tmp_path / "Book One.gemini.ocr.json").exists()


def make_pdf(path, n_pages):
    kids = " ".join(f"{3 + i} 0 R" for i in range(n_pages))
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>"]
    objs += ["<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>"] * n_pages
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n".encode()
    path.write_bytes(out)


def test_render_falls_back_to_pdfium_when_poppler_has_no_page(tmp_path, monkeypatch):
    pytest.importorskip("pypdfium2")
    pdf2image = pytest.importorskip("pdf2image")
    pdf = tmp_path / "ten.pdf"
    make_pdf(pdf, 10)
    monkeypatch.setattr(pdf2image, "convert_from_path", lambda *a, **k: [])     # poppler sees nothing
    data, mime = g.render_page(pdf, 9, 50, "jpeg", 80)
    assert mime == "image/jpeg" and data.startswith(b"\xff\xd8")
    with pytest.raises(RuntimeError, match="no page 11"):
        g.render_page(pdf, 11, 50, "jpeg", 80)


def test_blank_confident_page_is_not_retried_but_unsure_empty_page_is():
    blank = {"ok": True, "data": {"confidence": 5, "blocks": []}}
    unsure = {"ok": True, "data": {"confidence": 1, "blocks": []}}
    assert not g.needs_retry(blank, 2) and g.needs_retry(unsure, 2)


def test_bad_result_lines_are_skipped_not_fatal(book, tmp_path):
    def with_junk(model, keys):
        lines = [result_line(k) for k in keys]
        return lines[:1] + ["this is not json", json.dumps({"no_key": 1}), ""] + lines[1:]

    c = FakeClient(results_for=with_junk)
    run(["submit", str(book)], c)
    run(["collect", str(book)], c)
    st = json.loads((tmp_path / "Book One.gemini" / "state.json").read_text())
    assert st["jobs"][0]["collected"] is True
    ocr = json.loads((tmp_path / "Book One.gemini.ocr.json").read_text(encoding="utf-8"))
    assert all(page == ["اردو متن"] for page in ocr)          # all 4 real pages still collected
    log = next(tmp_path.glob("gemini_urdu-*.log")).read_text(encoding="utf-8")
    assert "line 2 is unreadable" in log and "line 3 is unreadable" in log


def test_parse_result_line_rejects_missing_key():
    for bad in ('{"foo": 1}', '[1, 2]', '{"key": "page-1", "response": {}}'):
        with pytest.raises(ValueError):
            g.parse_result_line(bad)
