from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    PayloadSchemaType  # ← add this
)
import uuid
from config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION, QDRANT_CREATE_COLLECTION

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)
from qdrant_client.models import Filter, FieldCondition, MatchValue

def get_all_chunks(pdf_url: str) -> list[str]:
    all_chunks = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="pdf_url",
                        match=MatchValue(value=pdf_url)
                    )
                ]
            ),
            limit=100,            # page size — tune as needed
            offset=offset,
            with_payload=True,
            with_vectors=False,   # we don't need the vectors back
        )

        all_chunks.extend(points)

        if offset is None:
            break

    # sort by chunk_index so the summary reads in original document order.
    # Documents uploaded before ingest ran once were stored up to three times:
    # each chunk is returned once.
    all_chunks.sort(key=lambda p: p.payload["chunk_index"])
    seen, unique = set(), []
    for p in all_chunks:
        if p.payload["chunk_index"] in seen:
            continue
        seen.add(p.payload["chunk_index"])
        unique.append(p.payload["text"])
    return unique

_ensured = False


class CollectionMissing(RuntimeError):
    """The configured collection doesn't exist, and this service may not
    create it (config.QDRANT_CREATE_COLLECTION): almost certainly a misnamed
    QDRANT_COLLECTION, which would otherwise make every document look
    unindexed."""


def ensure_collection():
    global _ensured
    if _ensured:
        return
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION not in existing:
        if not QDRANT_CREATE_COLLECTION:
            raise CollectionMissing(
                f"Qdrant collection {QDRANT_COLLECTION!r} does not exist (existing: {', '.join(existing) or 'none'}). "
                "Fix QDRANT_COLLECTION, or set QDRANT_CREATE_COLLECTION=1 to create it on purpose.")
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=1024,
                distance=Distance.COSINE
            )
        )
        # ← create index on pdf_url so filtering works
        client.create_payload_index(
            collection_name=QDRANT_COLLECTION,
            field_name="pdf_url",
            field_schema=PayloadSchemaType.KEYWORD
        )

        client.create_payload_index(
    collection_name=QDRANT_COLLECTION,
    field_name="image",
    field_schema=PayloadSchemaType.KEYWORD
)

        client.create_payload_index(
            collection_name=QDRANT_COLLECTION,
            field_name="topic",
            field_schema=PayloadSchemaType.KEYWORD
        )
    # Added after the collection first existed: created here for an existing
    # collection too (creating an index that exists is a no-op).
    for field, schema in (("content_hash", PayloadSchemaType.KEYWORD),
                          ("char_start", PayloadSchemaType.INTEGER),
                          ("chunk_index", PayloadSchemaType.INTEGER)):
        client.create_payload_index(collection_name=QDRANT_COLLECTION, field_name=field, field_schema=schema)
    _ensured = True


def _url_filter(pdf_url: str) -> Filter:
    return Filter(must=[FieldCondition(key="pdf_url", match=MatchValue(value=pdf_url))])


def count_points(pdf_url: str) -> int:
    """How many chunks are stored for this file (0 if none, or no collection yet)."""
    ensure_collection()
    return client.count(collection_name=QDRANT_COLLECTION, count_filter=_url_filter(pdf_url), exact=True).count


def copy_points_for_hash(content_hash: str, pdf_url: str) -> int:
    """Stores, under `pdf_url`, the chunks of an earlier upload of the same
    bytes (same SHA-256): its vectors are reused, nothing is embedded. Returns
    how many were copied (0 if no earlier upload is indexed)."""
    ensure_collection()
    hash_filter = Filter(must=[FieldCondition(key="content_hash", match=MatchValue(value=content_hash))])
    first, _ = client.scroll(collection_name=QDRANT_COLLECTION, scroll_filter=hash_filter, limit=1, with_payload=True)
    if not first:
        return 0
    source = first[0].payload["pdf_url"]
    copied, offset = 0, None
    while True:
        points, offset = client.scroll(collection_name=QDRANT_COLLECTION, scroll_filter=_url_filter(source),
                                       limit=256, offset=offset, with_payload=True, with_vectors=True)
        if points:
            client.upsert(collection_name=QDRANT_COLLECTION, points=[
                PointStruct(id=str(uuid.uuid4()), vector=p.vector, payload={**p.payload, "pdf_url": pdf_url})
                for p in points
            ])
            copied += len(points)
        if offset is None:
            return copied

def search_similar(query_vector: list[float], file_url: str, top_k: int = 5) -> list[str]:
    results = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        limit=top_k,
        query_filter={
            "must": [
                {
                    "key": "pdf_url",            # ← changed to pdf_url
                    "match": { "value": file_url }
                }
            ]
        }
    ).points
    # Documents stored before ingest ran once hold each chunk up to three
    # times: the same text is returned once.
    seen, texts = set(), []
    for hit in results:
        if hit.payload["text"] not in seen:
            seen.add(hit.payload["text"])
            texts.append(hit.payload["text"])
    return texts


def store_chunks(
    chunks: list[str],
    embeddings: list[list[float]],
    pdf_url: str,
    topics: list[str | None] | None = None,
    metadata: dict | None = None,          # ← new
    offsets: list[int] | None = None,      # each chunk's start in the parsed text
    content_hash: str | None = None,       # SHA-256 of the file, for re-uploads
    topic_ids: list[str | None] | None = None,  # each chunk's topic's stable id
    index_gen: str | None = None,          # this indexing pass (see drop_other_generations)
):
    ensure_collection()

    points = []

    for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
        payload = {
            "text": chunk,
            "pdf_url": pdf_url,
            "chunk_index": i,
        }

        if topics and i < len(topics) and topics[i]:
            payload["topic"] = topics[i]

        if offsets and i < len(offsets):
            payload["char_start"] = offsets[i]

        if content_hash:
            payload["content_hash"] = content_hash

        if topic_ids and i < len(topic_ids) and topic_ids[i]:
            payload["topic_id"] = topic_ids[i]

        # How many chunks the document has: a store cut short (a crash, Qdrant
        # going away mid-upload) is then seen as partial, not as complete.
        payload["chunks_total"] = len(chunks)
        if index_gen:
            payload["index_gen"] = index_gen

        if metadata:                        # ← new — e.g. {"file_type": "image", "page": 1}
            payload.update(metadata)

        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload=payload,
            )
        )

    BATCH_SIZE = 100
    for i in range(0, len(points), BATCH_SIZE):
        batch = points[i:i + BATCH_SIZE]
        client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=batch,
        )

def _even_sample(items: list, budget_chars: int) -> list:
    """Items (in document order) spread evenly across the whole list, until
    their text fills `budget_chars`: a range larger than its budget is
    covered from start to end, not cut off after its first pages."""
    total = sum(len(i["text"]) for i in items)
    if total <= budget_chars:
        return items
    keep = max(1, int(len(items) * budget_chars / total))
    step = len(items) / keep
    return [items[int(k * step)] for k in range(keep)]


def chunks_for_ranges(pdf_url: str, ranges: list[tuple[int, int]] | None, budget_chars: int) -> dict:
    """The document's chunks within the given character ranges (each topic's
    range), or the whole document when `ranges` is empty, sampled evenly to
    fit `budget_chars` overall. The budget is split across ranges in
    proportion to their size. Each chunk appears once, in document order.

    Returns {"chunks": [{text, char_start, chunk_index, range}],
             "ranges": [{"available_chars", "returned_chars"}],
             "located": bool}. located is False for a document stored before
    chunk offsets were kept: ranges can't be applied to it, and the caller
    falls back to search."""
    ensure_collection()
    points, offset = [], None
    while True:
        batch, offset = client.scroll(collection_name=QDRANT_COLLECTION, scroll_filter=_url_filter(pdf_url),
                                      limit=256, offset=offset, with_payload=True, with_vectors=False)
        points.extend(batch)
        if offset is None:
            break
    seen, chunks = set(), []
    for p in sorted(points, key=lambda p: p.payload.get("chunk_index", 0)):
        idx = p.payload.get("chunk_index")
        if idx in seen:
            continue
        seen.add(idx)
        chunks.append({"text": p.payload["text"], "char_start": p.payload.get("char_start"), "chunk_index": idx})
    located = bool(chunks) and all(c["char_start"] is not None for c in chunks)
    if not ranges or not located:
        picked = _even_sample(chunks, budget_chars)
        return {"chunks": [{**c, "range": None} for c in picked],
                "ranges": [], "located": located or not ranges}

    # A chunk belongs to every range it overlaps, not only the one it starts
    # in: chunks start every 450 characters, so a section shorter than that
    # can have none starting inside it although its text is stored.
    groups = []
    for start, end in ranges:
        groups.append([c for c in chunks if c["char_start"] < end and c["char_start"] + len(c["text"]) > start])
    sizes = [sum(len(c["text"]) for c in g) for g in groups]
    total = sum(sizes) or 1
    picked, report = [], []
    for i, g in enumerate(groups):
        share = int(budget_chars * sizes[i] / total)
        chosen = _even_sample(g, max(share, 1)) if g else []
        picked.extend({**c, "range": i} for c in chosen)
        report.append({"available_chars": sizes[i], "returned_chars": sum(len(c["text"]) for c in chosen)})
    unique, seen = [], set()
    for c in sorted(picked, key=lambda c: c["char_start"]):
        if c["chunk_index"] not in seen:
            seen.add(c["chunk_index"])
            unique.append(c)
    return {"chunks": unique, "ranges": report, "located": True}


def stored_text(pdf_url: str | None = None, content_hash: str | None = None) -> str:
    """The document's text rebuilt from its stored chunks, each at its offset
    (overlaps merged) — for a scanned PDF already read once, so it isn't read
    again. By URL, or by the file's hash for another upload of the same bytes.
    "" when nothing with offsets is stored."""
    ensure_collection()
    if not pdf_url and content_hash:
        hash_filter = Filter(must=[FieldCondition(key="content_hash", match=MatchValue(value=content_hash))])
        first, _ = client.scroll(collection_name=QDRANT_COLLECTION, scroll_filter=hash_filter, limit=1, with_payload=True)
        if not first:
            return ""
        pdf_url = first[0].payload["pdf_url"]
    if not pdf_url:
        return ""
    chunks = chunks_for_ranges(pdf_url, None, budget_chars=10**9)["chunks"]
    if not chunks or any(c["char_start"] is None for c in chunks):
        return ""
    text = ""
    for c in sorted(chunks, key=lambda c: c["char_start"]):
        start = c["char_start"]
        if start >= len(text):
            text += " " * (start - len(text)) + c["text"]
        elif start + len(c["text"]) > len(text):
            text += c["text"][len(text) - start:]
    return text


def _scroll_payloads(pdf_url: str, fields: list[str], collection: str = None) -> list[dict]:
    out, offset = [], None
    while True:
        batch, offset = client.scroll(collection_name=collection or QDRANT_COLLECTION, scroll_filter=_url_filter(pdf_url),
                                      limit=512, offset=offset, with_payload=fields, with_vectors=False)
        out.extend(p.payload for p in batch)
        if offset is None:
            return out


def index_status(pdf_url: str, look_elsewhere: bool = True) -> dict:
    """What is stored for one document, without its text:
    points (stored copies), chunks (distinct), expected (when the store wrote
    it), complete (every chunk 0..n-1 there, and as many as expected),
    located (offsets stored, so topic ranges apply), collection, and —
    for a document with nothing here — how many points other collections
    hold for it (a document indexed while QDRANT_COLLECTION named another)."""
    ensure_collection()
    payloads = _scroll_payloads(pdf_url, ["chunk_index", "char_start", "chunks_total"])
    indices = {p.get("chunk_index") for p in payloads if p.get("chunk_index") is not None}
    totals = [p["chunks_total"] for p in payloads if isinstance(p.get("chunks_total"), int)]
    expected = max(totals) if totals else None
    contiguous = bool(indices) and indices == set(range(max(indices) + 1))
    complete = contiguous and (expected is None or len(indices) >= expected)
    status = {
        "collection": QDRANT_COLLECTION,
        "points": len(payloads),
        "chunks": len(indices),
        "expected": expected,
        "complete": complete,
        "located": bool(payloads) and all(p.get("char_start") is not None for p in payloads),
    }
    if not payloads and look_elsewhere:
        elsewhere = {}
        for c in client.get_collections().collections:
            if c.name == QDRANT_COLLECTION:
                continue
            try:
                n = client.count(collection_name=c.name, count_filter=_url_filter(pdf_url), exact=True).count
            except Exception:
                continue
            if n:
                elsewhere[c.name] = n
        status["elsewhere"] = elsewhere
    return status


def drop_other_generations(pdf_url: str, index_gen: str) -> None:
    """Removes the document's points from any earlier indexing, once a new
    one is fully stored: readers never see the document with nothing."""
    from qdrant_client.models import FilterSelector
    client.delete(collection_name=QDRANT_COLLECTION, points_selector=FilterSelector(filter=Filter(
        must=[FieldCondition(key="pdf_url", match=MatchValue(value=pdf_url))],
        must_not=[FieldCondition(key="index_gen", match=MatchValue(value=index_gen))],
    )))


def collection_health() -> dict:
    """The configured collection, whether it exists and how many points it
    holds — for /health and the start-up log."""
    names = [c.name for c in client.get_collections().collections]
    exists = QDRANT_COLLECTION in names
    points = client.get_collection(QDRANT_COLLECTION).points_count if exists else 0
    return {"collection": QDRANT_COLLECTION, "exists": exists, "points": points, "others": [n for n in names if n != QDRANT_COLLECTION]}
