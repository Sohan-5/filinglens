# FilingLens API. CPU-only; the embedding and reranker models are baked in so the container starts
# offline and makes no paid calls (default generator is the extractive one).
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/models HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install ".[agent,mcp]"

COPY data/corpus ./data/corpus
COPY data/index ./data/index
COPY evals ./evals

# Download models and verify the index matches the corpus at build time.
RUN python -c "from filinglens.config import get_settings as g; from filinglens.index.embed import embed_query, rerank_scores; s=g(); embed_query('warm up', s.dense_model); rerank_scores('q', ['warm up'], s.rerank_model)" \
 && FILINGLENS_DATA_DIR=/app/data FILINGLENS_CORPUS_PATH=/app/data/corpus/chunks.jsonl.gz FILINGLENS_INDEX_DIR=/app/data/index filinglens index

RUN useradd --create-home --uid 10001 app && chown -R app /app /opt/models
USER app

ENV FILINGLENS_DATA_DIR=/app/data \
    FILINGLENS_CORPUS_PATH=/app/data/corpus/chunks.jsonl.gz \
    FILINGLENS_INDEX_DIR=/app/data/index \
    FILINGLENS_TRUST_PROXY_HEADERS=true \
    PORT=8000

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/healthz')"
CMD ["sh", "-c", "uvicorn filinglens.api.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
