import logging
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from medquery.api.dependencies import create_rag_pipeline
from medquery.api.mapper import to_query_response
from medquery.api.schemas import QueryRequest, QueryResponse

logger = logging.getLogger(__name__)

app = FastAPI(
    title="MedQuery API",
    description=(
        "Retrieval-Augmented Generation API for grounded "
        "medical question answering."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = create_rag_pipeline()


@app.middleware("http")
async def log_request(request: Request, call_next):
    request_id = str(uuid4())
    started_at = perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "Request failed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
            },
        )
        raise

    duration_ms = (perf_counter() - started_at) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "Request completed",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": round(duration_ms, 2),
        },
    )
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    response = pipeline.run(query=request.question)
    return to_query_response(response)
