# What a failed call answers. A failure of the embedding service (Cohere) or
# the vector store (Qdrant) is a 503 saying which, so the app tells the reader
# "something went wrong — try again", never "your document doesn't cover
# this" — an empty result is reserved for a document that has no text there.

from fastapi import HTTPException

from services.embedder import EmbeddingUnavailable
from services.vector_store import CollectionMissing
from services import rag_log


def unavailable(err: Exception, op: str, url: str | None = None) -> HTTPException:
    if isinstance(err, EmbeddingUnavailable):
        code, reason = "embedding_unavailable", err.reason
    elif isinstance(err, CollectionMissing):
        code, reason = "collection_missing", "qdrant_collection_missing"
    else:
        # Anything else on these paths is the vector store (Qdrant) — refused,
        # timed out or unreachable.
        code, reason = "vector_store_unavailable", f"qdrant:{type(err).__name__}"
    rag_log.event(f"{op}_failed", url, code=code, reason=reason)
    return HTTPException(status_code=503, detail={"code": code, "reason": reason, "message": str(err)[:300]})


def is_service_error(err: Exception) -> bool:
    """Cohere or Qdrant failing (rather than the file: a download refused, a
    page that can't be parsed)."""
    if isinstance(err, (EmbeddingUnavailable, CollectionMissing)):
        return True
    module = type(err).__module__ or ""
    return module.startswith(("qdrant_client", "httpx", "httpcore", "grpc"))
