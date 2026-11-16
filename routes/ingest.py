from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from services.ingest import ingest
from services.errors import is_service_error, unavailable
from services import rag_log
import traceback


router = APIRouter()

class IngestRequest(BaseModel):
    pdf_url: str   # ← renamed from pdf_url (Node.js sends any file URL now)
    mode: str = "auto"   # "rebuild": index again even if complete (services/ingest.py)


def _ingest_or_http_error(url: str, mode: str = "auto") -> dict:
    try:
        return ingest(url, mode="rebuild" if mode == "rebuild" else "auto")
    except ValueError as e:
        raise HTTPException(status_code=415, detail=str(e))
    except Exception as e:
        if is_service_error(e):
            raise unavailable(e, "index", url)
        traceback.print_exc()
        rag_log.event("index_failed", url, reason=f"{type(e).__name__}")
        raise HTTPException(status_code=500, detail=str(e))


# Both endpoints index the file once (services/ingest.py) and answer with its
# topics: whichever arrives first does the work, the other finds it done.
# text_status says whether there was text to index: "ok", "little_text" or
# "no_text" (a scanned page with no text layer, for instance).
@router.post("/process")
def process_file(req: IngestRequest):
    return _ingest_or_http_error(req.pdf_url, req.mode)


@router.post("/topic")
def topics_for_file(req: IngestRequest):
    return _ingest_or_http_error(req.pdf_url)
