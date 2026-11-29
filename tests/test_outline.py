"""/outline: a document's topics within a second or two of upload, without
embedding or storing anything — and the same topics, with the same ids, that
/process then indexes, from one download and one parse."""
import shutil
import threading
import time

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from services import ingest as ingest_mod, vector_store

FIXTURE = __file__.replace("test_outline.py", "fixtures/chapter.pdf")
BLANK = __file__.replace("test_outline.py", "fixtures/blank.pdf")
SCAN_TEXT = "# 1. Cells\n\n" + "Cells are the basic unit of life. " * 15 + "\n\n# 2. Energy\n\n" + "Cells release energy from glucose. " * 15


@pytest.fixture()
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(vector_store, "client", QdrantClient(":memory:"))
    monkeypatch.setattr(vector_store, "_ensured", False)
    calls = {"embed": 0, "download": 0, "ocr": 0, "embed_delay": 0.0}

    def fake_embed(texts):
        calls["embed"] += 1
        time.sleep(calls["embed_delay"])
        return [[float(len(t) % 7), 1.0] + [0.0] * 1022 for t in texts]

    def fake_download(url):
        calls["download"] += 1
        path = tmp_path / f"{calls['download']}-{url.rsplit('/', 1)[-1]}"
        if url.endswith("corrupt.pdf"):
            path.write_bytes(b"%PDF-1.7\n this is not a real PDF \x00\x01")
        else:
            shutil.copy(BLANK if url.endswith("blank.pdf") else FIXTURE, path)
        return str(path), ".pdf"

    def fake_ocr(path):
        calls["ocr"] += 1
        return {"text": SCAN_TEXT, "pages_read": 1, "pages_total": 1}

    monkeypatch.setattr(ingest_mod, "embed_texts", fake_embed)
    monkeypatch.setattr(ingest_mod, "download_file", fake_download)
    monkeypatch.setattr(ingest_mod, "ocr_pdf", fake_ocr)
    return calls


URL = "http://s3.local/b/u1/chapter.pdf"


def test_outline_finds_topics_without_embedding_or_storing(env):
    result = ingest_mod.outline(URL)
    assert result["text_status"] == "ok" and not result["needs_ocr"]
    assert [t["title"] for t in result["topics"]], "the fixture has headings"
    for t in result["topics"]:
        assert t["id"].startswith("t") and t["chars"] == t["charEnd"] - t["charStart"]
    assert env["embed"] == 0
    assert vector_store.count_points(URL) == 0


def test_outline_and_process_agree_and_share_one_download(env):
    first = ingest_mod.outline(URL)
    indexed = ingest_mod.ingest(URL)
    assert env["download"] == 1
    assert indexed["topics"] == first["topics"]
    assert indexed["content_hash"] == first["content_hash"]
    assert indexed["chunks_stored"] > 0


def test_outline_answers_while_process_is_still_embedding(env):
    env["embed_delay"] = 1.5
    worker = threading.Thread(target=ingest_mod.ingest, args=(URL,))
    worker.start()
    time.sleep(0.2)  # /process has read the file and is embedding
    started = time.monotonic()
    result = ingest_mod.outline(URL)
    took = time.monotonic() - started
    worker.join()
    assert result["topics"] and took < 1.0, f"outline waited {took:.2f}s for the embedding"
    assert env["download"] == 1


def test_a_scan_answers_needs_ocr_at_once_and_process_reads_it(env):
    result = ingest_mod.outline("http://s3.local/b/u1/blank.pdf")
    assert result["needs_ocr"] and result["topics"] == [] and env["ocr"] == 0
    indexed = ingest_mod.ingest("http://s3.local/b/u1/blank.pdf")
    assert [t["title"] for t in indexed["topics"]] == ["1. Cells", "2. Energy"] and env["ocr"] == 1
    # Read once: its outline now comes from the stored text.
    again = ingest_mod.outline("http://s3.local/b/u1/blank.pdf")
    assert [t["title"] for t in again["topics"]] == ["1. Cells", "2. Energy"]
    assert again["ocr"] == {"reused": True} and env["ocr"] == 1


def test_a_scan_with_the_store_down_still_answers(env, monkeypatch):
    def down(**_):
        raise ConnectionError("qdrant down")
    monkeypatch.setattr(vector_store, "stored_text", down)
    result = ingest_mod.outline("http://s3.local/b/u1/blank.pdf")
    assert result["needs_ocr"] and result["topics"] == []


def test_a_damaged_file_says_why(env):
    with pytest.raises(ValueError, match="damaged"):
        ingest_mod.outline("http://s3.local/b/u1/corrupt.pdf")


def test_routes(env):
    from main import app
    client = TestClient(app)
    assert client.get("/ping").json() == {"ok": True}
    ok = client.post("/outline", json={"pdf_url": URL})
    assert ok.status_code == 200 and ok.json()["topics"]
    bad = client.post("/outline", json={"pdf_url": "http://s3.local/b/u1/corrupt.pdf"})
    assert bad.status_code == 415 and "damaged" in bad.json()["detail"]


def test_a_placeholder_bookmark_outline_falls_back_to_the_headings(tmp_path):
    """NCERT's leph103.pdf carries one bookmark, "Untitled": the chapter's
    headings on its pages are its topics, not that."""
    import pymupdf
    from services.topic_extractor import extract_topics
    src = pymupdf.open(FIXTURE)
    path = tmp_path / "untitled-outline.pdf"
    src.set_toc([[1, "Untitled", 1]])
    src.save(str(path))
    from services.file_parser import parse_file
    text = parse_file(str(path), ".pdf")
    titles = [t.title for t in extract_topics(str(path), ".pdf", text)]
    assert titles != ["Untitled"] and len(titles) >= 2
    # A real outline is still used as it is.
    src.set_toc([[1, "Part A", 1], [1, "Part B", 1]])
    real = tmp_path / "outline.pdf"
    src.save(str(real))
    assert [t.title for t in extract_topics(str(real), ".pdf", parse_file(str(real), ".pdf"))] == ["Part A", "Part B"]
