"""Copies documents indexed into the wrong Qdrant collection into the right one.

From 2026-11-11 the production service ran with QDRANT_COLLECTION=socrate_data
while every earlier document is in socrate_docs, so each side's documents were
invisible to the other. This copies the documents in --source that --target
lacks (or holds only partly) — vectors and all, so nothing is embedded again
and no Cohere call is made.

  Dry run (the default; reads only):
    python -I -B scripts/copy_documents.py --source socrate_data --target socrate_docs
  Copy:
    python -I -B scripts/copy_documents.py --source socrate_data --target socrate_docs --apply

Safe to stop and run again: points keep their ids (an upsert of the same point
is a no-op), and a document the target already holds in full is skipped. It
never deletes anything and never creates a collection. QDRANT_URL and
QDRANT_API_KEY come from the environment (or --env-file).
"""

import argparse
import collections
import sys
import time

from dotenv import dotenv_values
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct


def documents(client, collection):
    """{pdf_url: set(chunk_index)} for every document in a collection."""
    docs, offset = collections.defaultdict(set), None
    while True:
        batch, offset = client.scroll(collection_name=collection, limit=1000, offset=offset,
                                      with_payload=["pdf_url", "chunk_index"], with_vectors=False)
        for p in batch:
            docs[p.payload.get("pdf_url")].add(p.payload.get("chunk_index"))
        if offset is None:
            return docs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--apply", action="store_true", help="copy (without it: report only)")
    ap.add_argument("--env-file", help="a .env holding QDRANT_URL / QDRANT_API_KEY")
    ap.add_argument("--pause", type=float, default=0.2, help="seconds between documents (default 0.2)")
    args = ap.parse_args(argv)

    import os
    env = {**(dotenv_values(args.env_file) if args.env_file else {}), **os.environ}
    if not env.get("QDRANT_URL"):
        sys.exit("QDRANT_URL is not set (environment or --env-file).")
    client = QdrantClient(url=env["QDRANT_URL"], api_key=env.get("QDRANT_API_KEY"), timeout=120, check_compatibility=False)
    names = [c.name for c in client.get_collections().collections]
    for name in (args.source, args.target):
        if name not in names:
            sys.exit(f"Collection {name!r} doesn't exist (existing: {', '.join(names)}). Nothing was changed.")

    print(f"{'COPYING' if args.apply else 'DRY RUN (nothing is written)'}: {args.source} → {args.target}")
    src, dst = documents(client, args.source), documents(client, args.target)
    todo = [(url, idx) for url, idx in src.items() if url and not idx <= dst.get(url, set())]
    held = sum(1 for url, idx in src.items() if url and idx <= dst.get(url, set()))
    print(f"{len(src)} documents in {args.source}; {held} already in {args.target} in full; {len(todo)} to copy.")

    copied = 0
    for n, (url, idx) in enumerate(todo, 1):
        missing = len(idx - dst.get(url, set()))
        label = f"[{n}/{len(todo)}] doc {__import__('hashlib').sha1(url.encode()).hexdigest()[:12]}: {len(idx)} chunks, {missing} missing in target"
        if not args.apply:
            print(label)
            continue
        offset, points = None, 0
        flt = Filter(must=[FieldCondition(key="pdf_url", match=MatchValue(value=url))])
        while True:
            batch, offset = client.scroll(collection_name=args.source, scroll_filter=flt, limit=256, offset=offset,
                                          with_payload=True, with_vectors=True)
            if batch:
                client.upsert(collection_name=args.target, wait=True,
                              points=[PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in batch])
                points += len(batch)
            if offset is None:
                break
        copied += 1
        print(f"{label} → copied {points} points")
        time.sleep(args.pause)

    if args.apply:
        print(f"Done: {copied} documents copied. Run again to check: it should report 0 to copy.")
    else:
        print("Dry run only. Add --apply to copy.")


if __name__ == "__main__":
    main()
