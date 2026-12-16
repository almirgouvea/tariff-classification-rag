"""The HTTP service: `uvicorn tariff_classifier.api.app:app` (local only; stage 12 publishes).

- `POST /classify` takes `{"description": "..."}` (3 to 4000 characters after trimming) and
  returns the code, the HTS line and duty rate, the cited rulings with the passages that were
  retrieved, the cost and the latency. An abstention is a 200 with `abstained: true`.
- `GET /health` says whether the index is reachable; it never calls a paid provider.

Clients get generic errors (422 invalid request, 503 try later, 500 with a request id); the
detail goes to the server log as an exception class, never as a message, which could echo a
key or a database URL (rule 7). The log never holds the description itself either.
"""

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from tariff_classifier.api.errors import is_unavailable
from tariff_classifier.api.limits import retry_after_header
from tariff_classifier.api.schemas import (
    MAX_CHARS,
    MIN_CHARS,
    Citation,
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
    HtsInfo,
)
from tariff_classifier.api.service import Service, load_service
from tariff_classifier.config import ServiceSettings
from tariff_classifier.rag.vector_rag import RagResult

log: Final = logging.getLogger("tariff_classifier.api")

CROSS_URL: Final = "https://rulings.cbp.gov/ruling/{ruling}"
INVALID: Final = {
    "error": "invalid_request",
    "detail": f'send JSON {{"description": "..."}} with {MIN_CHARS} to {MAX_CHARS} characters',
}


def configure_logging() -> None:
    """Print the per-request lines under uvicorn, which configures only its own loggers."""
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)-9s %(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def _default_load() -> Service:
    configure_logging()
    return load_service(ServiceSettings(), Path("data"))


def citations(result: RagResult) -> list[Citation]:
    """Each cited ruling with the passages of it that were retrieved, in retrieval order."""
    out = []
    for ruling in result.classification.cited_rulings:
        chunks = [
            d
            for d in result.documents
            if d.metadata.get("source") == "ruling" and d.metadata.get("ref") == ruling
        ]
        url = next((str(d.metadata["url"]) for d in chunks if d.metadata.get("url")), None)
        out.append(
            Citation(
                ruling=ruling,
                url=url or CROSS_URL.format(ruling=ruling),
                passages=[d.page_content for d in chunks],
            )
        )
    return out


def _response(
    service: Service, request_id: str, result: RagResult, latency_ms: int
) -> ClassifyResponse:
    c = result.classification
    entry = service.hts.entry(c.code) if c.code is not None else None
    return ClassifyResponse(
        request_id=request_id,
        code=str(c.code) if c.code is not None else None,
        abstained=c.code is None,
        abstain_reason=c.abstain_reason,
        hts=HtsInfo(description=entry.description, general_rate=entry.general_rate)
        if entry
        else None,
        citations=citations(result),
        cost_usd=c.cost_usd,
        latency_ms=latency_ms,
    )


def create_app(
    load: Callable[[], Service] | None = None,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> FastAPI:
    loader = load or _default_load

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = loader()
        app.state.service = service
        try:
            yield
        finally:
            service.close()

    app = FastAPI(title="Tariff classifier", version="0.8.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        log.info("status=422 outcome=invalid_request")
        return JSONResponse(INVALID, status_code=422)

    @app.middleware("http")
    async def unexpected(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Caught here, an error never reaches the server, which would log its message and traceback.
        try:
            return await call_next(request)
        except Exception as error:
            log.error("status=500 error=%s", type(error).__name__)
            return JSONResponse({"error": "internal_error"}, status_code=500)

    @app.post("/classify", response_model=ClassifyResponse)
    def classify(body: ClassifyRequest, request: Request) -> JSONResponse:
        service: Service = request.app.state.service
        if service.limiter is not None:
            client = request.client.host if request.client else "unknown"
            wait = service.limiter.check(client)
            if wait is not None:
                log.info("status=429 outcome=rate_limited")
                return JSONResponse(
                    {"error": "rate_limited"},
                    status_code=429,
                    headers={"Retry-After": retry_after_header(wait)},
                )
        request_id = uuid4().hex
        headers = {"X-Request-ID": request_id}
        start = clock()
        chars = len(body.description)
        try:
            result = service.answer(body.description, service.trace_config(request_id))
            latency_ms = round((clock() - start) * 1000)
            response = _response(service, request_id, result, latency_ms)
        except Exception as error:
            status = 503 if is_unavailable(error) else 500
            log.warning(
                "request_id=%s status=%s error=%s description_chars=%s",
                request_id,
                status,
                type(error).__name__,
                chars,
            )
            content: dict[str, str] = (
                {"error": "unavailable"}
                if status == 503
                else {"error": "internal_error", "request_id": request_id}
            )
            return JSONResponse(content, status_code=status, headers=headers)
        log.info(
            "request_id=%s status=200 outcome=%s cost_usd=%s latency_ms=%s description_chars=%s",
            request_id,
            response.code or f"abstained:{response.abstain_reason}",
            response.cost_usd,
            latency_ms,
            chars,
        )
        return JSONResponse(response.model_dump(mode="json"), headers=headers)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> JSONResponse:
        service: Service = request.app.state.service
        try:
            collection, built_at = service.health()
        except Exception as error:
            log.warning("health status=503 error=%s", type(error).__name__)
            return JSONResponse({"status": "unavailable"}, status_code=503)
        body = HealthResponse(status="ok", collection=collection, built_at=built_at)
        return JSONResponse(body.model_dump(mode="json"))

    return app


app = create_app()
