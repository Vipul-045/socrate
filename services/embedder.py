import time

import cohere
from config import COHERE_API_KEY, EMBEDDING_MODEL

client = cohere.Client(api_key=COHERE_API_KEY)

# Cohere takes at most 96 texts a call. They are sent one call at a time: the
# SDK's own batching sends them all at once, which on a rate-limited key (a
# trial key allows 40 calls a minute) turns one large upload into 429s.
BATCH = 96
# Waits before each retry of a call refused for its rate limit or failing on
# Cohere's side. The last ones span a rate-limit window (a minute).
RETRY_WAITS = (2, 6, 15, 40)


class EmbeddingUnavailable(RuntimeError):
    """Cohere refused or failed the call even after retries: the service is
    unavailable or rate-limited — never a sign the document has no text."""

    def __init__(self, reason: str, status: int | None = None):
        super().__init__(reason)
        self.reason = reason
        self.status = status


def _status_of(err: Exception) -> int | None:
    status = getattr(err, "status_code", None)
    return status if isinstance(status, int) else None


def _call(texts: list[str], input_type: str, waits=RETRY_WAITS) -> list[list[float]]:
    for attempt in range(len(waits) + 1):
        try:
            response = client.embed(texts=texts, model=EMBEDDING_MODEL, input_type=input_type)
            return response.embeddings
        except Exception as err:
            status = _status_of(err)
            retryable = status is None or status == 429 or status >= 500
            if not retryable or attempt == len(waits):
                kind = "rate_limited" if status == 429 else "unauthorized" if status in (401, 403) else "error"
                raise EmbeddingUnavailable(f"cohere_{kind}" + (f"_{status}" if status else f":{type(err).__name__}"), status) from err
            time.sleep(waits[attempt])
    raise AssertionError("unreachable")


def embed_texts(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        out.extend(_call(texts[i:i + BATCH], "search_document"))  # use this for ingesting
    return out


def embed_single(text: str) -> list[float]:
    # A reader is waiting on a search: two quick retries, not a minute.
    return _call([text], "search_query", waits=(1, 3))[0]
