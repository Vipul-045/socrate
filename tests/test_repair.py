"""A document's index can be checked (/index/status) and repaired: an upload
cut short is indexed again in full, a document stored before offsets were
kept can be rebuilt, and readers never see it with nothing stored meanwhile.
Failures of Cohere or Qdrant are 503s that say which — never an empty answer
that the app would read as "your document doesn't cover this"."""
import shutil

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from services import embedder, ingest as ingest_mod, vector_store

FIXTURE = __file__.replace("test_repair.py", "fixtures/chapter.pdf")
URL = "http://s3.local/b/u1/chapter.pdf"
VEC = [1.0] + [0.0] * 1023


@pytest.fixture()
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(vector_store, "client", QdrantClient(":memory:"))
    monkeypatch.setattr(vector_store, "_ensured", False)
    calls = {"embed": 0}

    def fake_embed(texts):
        calls["embed"] += 1
        if calls.get("fail"):
            raise embedder.EmbeddingUnavailable("cohere_rate_limited_429", 429)
        return [[float(len(t) % 7), 1.0] + [0.0] * 1022 for t in texts]

    def fake_download(url):
        path = tmp_path / url.rsplit("/", 1)[-1]
        shutil.copy(FIXTURE, path)
        return str(path), ".pdf"

    monkeypatch.setattr(ingest_mod, "embed_texts", fake_embed)
    monkeypatch.setattr(ingest_mod, "download_file", fake_download)
    return calls


def _indices(url=URL):
    return sorted(p["chunk_index"] for p in vector_store._scroll_payloads(url, ["chunk_index"]))


def test_a_complete_index_is_reused(env):
    first = ingest_mod.ingest(URL)
    status = vector_store.index_status(URL)
    assert status["complete"] and status["located"] and status["chunks"] == first["chunks_stored"] == status["expected"]
    again = ingest_mod.ingest(URL)
    assert again["reused"] == "url" and env["embed"] == 1


def test_an_upload_cut_short_is_indexed_again_in_full(env):
    first = ingest_mod.ingest(URL)
    n = first["chunks_stored"]
    # Qdrant went away after the first few chunks: drop the rest.
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue, Range
    vector_store.client.delete(vector_store.QDRANT_COLLECTION, points_selector=FilterSelector(filter=Filter(must=[
        FieldCondition(key="pdf_url", match=MatchValue(value=URL)), FieldCondition(key="chunk_index", range=Range(gte=3))])))
    partial = vector_store.index_status(URL)
    assert partial["chunks"] == 3 and partial["expected"] == n and not partial["complete"]

    repaired = ingest_mod.ingest(URL)
    assert repaired["chunks_stored"] == n and env["embed"] == 2
    assert _indices() == list(range(n)), "every chunk once: the partial store was replaced, not added to"
    assert vector_store.index_status(URL)["complete"]


def test_an_old_store_with_no_count_and_a_missing_tail_is_partial(env):
    # Stored before chunks_total existed: chunks 0-2 of a longer text.
    vector_store.store_chunks(["a", "b", "c"], [VEC] * 3, URL)
    for p in vector_store.client.scroll(vector_store.QDRANT_COLLECTION, limit=10)[0]:
        vector_store.client.delete_payload(vector_store.QDRANT_COLLECTION, keys=["chunks_total"], points=[p.id])
    out = ingest_mod.ingest(URL)
    assert out["chunks_stored"] > 3 and env["embed"] == 1
    assert vector_store.index_status(URL)["located"]


def test_rebuild_upgrades_a_document_stored_without_offsets(env):
    n = ingest_mod.ingest(URL)["chunks_stored"]
    for p in vector_store.client.scroll(vector_store.QDRANT_COLLECTION, limit=500)[0]:
        vector_store.client.delete_payload(vector_store.QDRANT_COLLECTION, keys=["char_start", "topic_id", "index_gen"], points=[p.id])
    assert not vector_store.index_status(URL)["located"]
    assert ingest_mod.ingest(URL)["reused"] == "url", "auto mode leaves a complete old store alone"
    ingest_mod.ingest(URL, mode="rebuild")
    status = vector_store.index_status(URL)
    assert status["located"] and status["points"] == n, "one generation left"


def test_a_failed_repair_leaves_the_old_chunks_readable(env):
    n = ingest_mod.ingest(URL)["chunks_stored"]
    env["fail"] = True
    with pytest.raises(embedder.EmbeddingUnavailable):
        ingest_mod.ingest(URL, mode="rebuild")
    assert vector_store.index_status(URL)["chunks"] == n


def test_topic_ids_are_stable_and_on_every_chunk(env):
    first = ingest_mod.ingest(URL)
    ids = [t["id"] for t in first["topics"]]
    assert all(i.startswith("t") for i in ids) and len(set(ids)) == len(ids)
    again = ingest_mod.ingest(URL, mode="rebuild")
    assert [t["id"] for t in again["topics"]] == ids
    labelled = vector_store._scroll_payloads(URL, ["topic", "topic_id"])
    assert any(p.get("topic_id") in ids for p in labelled)
    assert all((p.get("topic_id") is None) == (p.get("topic") is None) for p in labelled)


def test_a_document_in_another_collection_is_reported(env):
    vector_store.ensure_collection()
    vector_store.client.create_collection("socrate_data", vectors_config=vector_store.VectorParams(size=1024, distance=vector_store.Distance.COSINE))
    vector_store.client.upsert("socrate_data", points=[vector_store.PointStruct(id=1, vector=VEC, payload={"pdf_url": URL, "chunk_index": 0, "text": "x"})])
    status = vector_store.index_status(URL)
    assert status["points"] == 0 and status["elsewhere"] == {"socrate_data": 1}


def test_production_never_creates_a_missing_collection(monkeypatch):
    monkeypatch.setattr(vector_store, "client", QdrantClient(":memory:"))
    monkeypatch.setattr(vector_store, "_ensured", False)
    monkeypatch.setattr(vector_store, "QDRANT_CREATE_COLLECTION", False)
    with pytest.raises(vector_store.CollectionMissing, match="does not exist"):
        vector_store.ensure_collection()
    assert vector_store.client.get_collections().collections == []


def test_a_short_section_gets_the_chunk_that_overlaps_it(env):
    vector_store.ensure_collection()
    texts = [("x" * 500) for _ in range(4)]
    vector_store.store_chunks(texts, [VEC] * 4, URL, offsets=[0, 450, 900, 1350])
    # 460–890 holds no chunk start, but chunks 1 and (only just) 0 cover it.
    out = vector_store.chunks_for_ranges(URL, [(460, 890)], budget_chars=10000)
    assert [c["chunk_index"] for c in out["chunks"]] == [0, 1]
    assert out["ranges"][0]["available_chars"] > 0


# ── Cohere: retried, then a typed error ──

class _RateLimited(Exception):
    status_code = 429


def test_a_rate_limited_embed_is_retried(monkeypatch):
    attempts = []

    class Client:
        def embed(self, **kw):
            attempts.append(1)
            if len(attempts) < 3:
                raise _RateLimited()
            return type("R", (), {"embeddings": [[0.0]] * len(kw["texts"])})()

    monkeypatch.setattr(embedder, "client", Client())
    monkeypatch.setattr(embedder.time, "sleep", lambda s: None)
    assert embedder.embed_texts(["a", "b"]) == [[0.0], [0.0]]
    assert len(attempts) == 3


def test_an_embed_refused_every_time_is_embedding_unavailable(monkeypatch):
    class Client:
        def embed(self, **kw):
            raise _RateLimited()

    monkeypatch.setattr(embedder, "client", Client())
    monkeypatch.setattr(embedder.time, "sleep", lambda s: None)
    with pytest.raises(embedder.EmbeddingUnavailable) as err:
        embedder.embed_single("q")
    assert err.value.reason == "cohere_rate_limited_429"


def test_large_documents_are_embedded_96_at_a_time_one_call_after_another(monkeypatch):
    sizes = []

    class Client:
        def embed(self, **kw):
            sizes.append(len(kw["texts"]))
            return type("R", (), {"embeddings": [[0.0]] * len(kw["texts"])})()

    monkeypatch.setattr(embedder, "client", Client())
    assert len(embedder.embed_texts(["t"] * 200)) == 200
    assert sizes == [96, 96, 8]


# ── The routes: failures are 503s that say which service ──

@pytest.fixture()
def api(monkeypatch):
    from main import app
    monkeypatch.setattr(vector_store, "client", QdrantClient(":memory:"))
    monkeypatch.setattr(vector_store, "_ensured", False)
    vector_store.ensure_collection()
    vector_store.store_chunks(["Glycolysis splits glucose."], [VEC], URL, offsets=[0])
    return TestClient(app)


def test_search_with_cohere_down_is_503_embedding_unavailable(api, monkeypatch, capsys):
    import routes.query as q

    def down(text):
        raise embedder.EmbeddingUnavailable("cohere_rate_limited_429", 429)

    monkeypatch.setattr(q, "embed_single", down)
    r = api.post("/query/search", json={"query": "6.2 Glycolysis", "pdf_url": URL})
    assert r.status_code == 503 and r.json()["detail"]["code"] == "embedding_unavailable"
    log = capsys.readouterr().err
    assert '"rag": "search_failed"' in log and "Glycolysis" not in log and URL not in log


def test_search_with_qdrant_down_is_503_vector_store_unavailable(api, monkeypatch):
    import routes.query as q
    from qdrant_client.http.exceptions import ResponseHandlingException

    monkeypatch.setattr(q, "embed_single", lambda text: VEC)

    def down(*a, **k):
        raise ResponseHandlingException(ConnectionError("refused"))

    monkeypatch.setattr(q, "search_similar", down)
    r = api.post("/query/search", json={"query": "x", "pdf_url": URL})
    assert r.status_code == 503 and r.json()["detail"]["code"] == "vector_store_unavailable"


def test_index_status_and_health(api):
    s = api.post("/index/status", json={"pdf_url": URL}).json()
    assert s["chunks"] == 1 and s["complete"] and s["located"]
    h = api.get("/health").json()
    assert h["ok"] and h["exists"] and h["points"] == 1 and h["collection"] == vector_store.QDRANT_COLLECTION


# ── Bookmarked PDFs: two topics on one page don't share a start ──

def test_bookmarks_on_one_page_start_at_their_headings(tmp_path):
    import pymupdf
    from services.topic_extractor import _extract_topics_pdf_toc
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "6.1 Overview")
    page.insert_text((72, 100), "Cells release energy from glucose.")
    page.insert_text((72, 140), "6.2 Glycolysis")
    page.insert_text((72, 170), "Glucose is split into pyruvate.")
    doc.set_toc([[1, "6.1 Overview", 1], [1, "6.2 Glycolysis", 1]])
    path = tmp_path / "toc.pdf"
    doc.save(str(path))
    topics = _extract_topics_pdf_toc(pymupdf.open(str(path)))
    assert topics[0].char_start < topics[1].char_start, [t.char_start for t in topics]
    assert topics[0].char_end == topics[1].char_start
