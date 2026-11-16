# Wires everything together and starts the server

from fastapi import FastAPI
from routes.ingest import router as ingest_router
from routes.query  import router as query_router

app = FastAPI(title="Socrate Python Service")

app.include_router(ingest_router)
app.include_router(query_router)


@app.on_event("startup")
def _say_which_collection():
    """The collection this service reads and writes, in the host's log at
    every start: a misnamed one (empty, or missing) shows at once."""
    from services import rag_log
    from services.vector_store import collection_health
    try:
        health = collection_health()
    except Exception as e:
        rag_log.event("startup_qdrant_unreachable", reason=type(e).__name__)
        return
    rag_log.event("startup", **health)
    if not health["exists"] or not health["points"]:
        rag_log.event("ALERT_collection_empty_or_missing", **health)

# Run with: uvicorn main:app --reload --port 8000