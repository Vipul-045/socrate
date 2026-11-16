# One line per event worth noticing in the host's logs (Render), as JSON:
# {"rag": "<event>", "doc": "<id>", ...}. Never document text, and never the
# file's URL — the document id is a short hash of it, the same one the
# backend logs (sha1 of the URL, first 12 hex digits).

import hashlib
import json
import sys
import time


def doc_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def event(name: str, url: str | None = None, **fields) -> None:
    line = {"rag": name, **({"doc": doc_id(url)} if url else {}), **fields, "at": int(time.time())}
    print(json.dumps(line, default=str), file=sys.stderr, flush=True)
