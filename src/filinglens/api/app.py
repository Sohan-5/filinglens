"""FastAPI service.

Production controls:
  * per-client token-bucket rate limiting (memory or Redis), with X-RateLimit-* and Retry-After headers
  * optional API-key auth (FILINGLENS_API_KEYS); clients are keyed by API key, else by client IP
  * request body cap, request timeout, request IDs, security headers
  * input guardrails, context screening and citation verification inside the pipeline
  * /healthz (liveness), /readyz (index loaded), /metrics (Prometheus)
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from ..companies import COMPANIES
from ..config import get_settings
from ..observability import METRICS, setup_logging, setup_tracing
from ..ratelimit import build_rate_limiter
from ..retrieval import MODES

log = logging.getLogger("filinglens.api")
STATIC = Path(__file__).parent / "static"
MAX_BODY_BYTES = 8 * 1024
REQUEST_TIMEOUT_S = 90


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: str | None = Field(default=None, description=f"one of {MODES}")
    k: int | None = Field(default=None, ge=1, le=20)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: str = "hybrid_rerank"
    k: int = Field(default=8, ge=1, le=50)
    tickers: list[str] | None = None


def create_app(answerer_factory=None, rate_limiter=None) -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)
    setup_tracing(settings.otel_exporter)
    state: dict = {}

    def _factory():
        if answerer_factory is not None:
            return answerer_factory()
        from ..runtime import get_answerer

        return get_answerer()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["limiter"] = rate_limiter or build_rate_limiter(settings)
        state["answerer"] = await run_in_threadpool(_factory)
        yield

    app = FastAPI(title="FilingLens", version="0.1.0", lifespan=lifespan,
                  description="Citation-verified answers from public SEC filings. Not investment advice.")
    api_keys = {k.strip() for k in settings.api_keys.split(",") if k.strip()}

    @app.middleware("http")
    async def envelope(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "request body too large"}, 413, headers={"X-Request-ID": rid})
        t0 = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        METRICS.requests.labels(path, str(response.status_code)).inc()
        METRICS.latency.labels(path).observe(time.perf_counter() - t0)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'"
        return response

    def client_key(request: Request) -> str:
        if api_keys:
            supplied = request.headers.get("x-api-key", "")
            if not any(hmac.compare_digest(supplied, k) for k in api_keys):
                raise HTTPException(401, "missing or invalid X-API-Key")
            return "key:" + hashlib.sha256(supplied.encode()).hexdigest()[:16]
        ip = request.client.host if request.client else "unknown"
        if settings.trust_proxy_headers:
            ip = request.headers.get("x-forwarded-for", ip).split(",")[0].strip()
        return "ip:" + ip

    async def rate_limited(request: Request, response: Response, key: str = Depends(client_key)) -> str:
        d = await state["limiter"].check(key)
        hdrs = {"X-RateLimit-Limit": str(d.limit), "X-RateLimit-Remaining": str(max(d.remaining, 0)),
                "X-RateLimit-Reset": str(int(d.reset_after_s + 0.999))}
        if not d.allowed:
            METRICS.rate_limited.inc()
            raise HTTPException(429, "rate limit exceeded", headers={**hdrs, "Retry-After": str(int(d.retry_after_s + 0.999))})
        response.headers.update(hdrs)
        return key

    @app.post("/v1/ask")
    async def ask(body: AskRequest, response: Response, _: str = Depends(rate_limited)):
        if body.mode and body.mode not in MODES:
            raise HTTPException(422, f"mode must be one of {MODES}")
        try:
            result = await asyncio.wait_for(
                run_in_threadpool(state["answerer"].ask, body.question, body.mode, body.k), REQUEST_TIMEOUT_S)
        except TimeoutError:
            raise HTTPException(504, "answer timed out") from None
        if result["status"] == "blocked":
            raise HTTPException(400, {"reason": result["guard"].get("reason"), "message": result["answer"]})
        return result

    @app.post("/v1/search")
    async def search(body: SearchRequest, _: str = Depends(rate_limited)):
        if body.mode not in MODES:
            raise HTTPException(422, f"mode must be one of {MODES}")
        retriever = state["answerer"].deps.retriever
        hits = await run_in_threadpool(retriever.search, body.query, body.k, body.mode, body.tickers)
        return {"hits": [{"chunk_id": h.chunk_id, "score": round(h.score, 4), "ticker": h.chunk["ticker"],
                          "fiscal_year": h.chunk["fiscal_year"], "section": h.chunk["section_title"],
                          "page": h.chunk["page"], "text": h.chunk["text"]} for h in hits]}

    @app.get("/v1/passages/{chunk_id}")
    async def passage(chunk_id: str, _: str = Depends(rate_limited)):
        c = state["answerer"].deps.retriever.index.get(chunk_id)
        if c is None:
            raise HTTPException(404, "unknown passage id")
        return c

    @app.get("/v1/companies")
    async def companies():
        return [{"ticker": c.ticker, "name": c.name, "sector": c.sector, "cik": c.cik} for c in COMPANIES]

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        ok = "answerer" in state
        return JSONResponse({"ready": ok, "provider": settings.llm_provider}, 200 if ok else 503)

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(generate_latest(METRICS.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
