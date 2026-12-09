"""OpenTelemetry tracing + Prometheus metrics + JSON logging."""

from __future__ import annotations

import json
import logging
import sys
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from prometheus_client import CollectorRegistry, Counter, Histogram

_configured = False


def setup_tracing(exporter: str = "none", service: str = "filinglens") -> None:
    """exporter: none | console | otlp (OTLP endpoint from OTEL_EXPORTER_OTLP_ENDPOINT, e.g. Jaeger)."""
    global _configured
    if _configured:
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    if exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter(out=sys.stderr)))
    elif exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _configured = True


tracer = trace.get_tracer("filinglens")


@contextmanager
def span(name: str, **attrs):
    with tracer.start_as_current_span(name) as s:
        for k, v in attrs.items():
            if v is not None:
                s.set_attribute(k, v if isinstance(v, str | int | float | bool) else str(v))
        yield s


class _Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter("fl_requests_total", "API requests", ["route", "status"], registry=r)
        self.latency = Histogram(
            "fl_request_seconds", "API latency", ["route"], registry=r,
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
        )
        self.rate_limited = Counter("fl_rate_limited_total", "Requests rejected by the rate limiter", registry=r)
        self.ratelimit_backend_errors = Counter("fl_ratelimit_backend_errors_total", "Rate limiter backend errors", registry=r)
        self.guardrail_blocks = Counter("fl_guardrail_blocks_total", "Requests blocked by guardrails", ["reason"], registry=r)
        self.refusals = Counter("fl_refusals_total", "Answers refused", ["reason"], registry=r)
        self.dropped_sentences = Counter("fl_verifier_dropped_total", "Sentences removed by the verifier", registry=r)
        self.flagged_chunks = Counter("fl_context_flagged_total", "Retrieved chunks quarantined as injection", registry=r)
        self.llm_cost = Counter("fl_llm_cost_usd_total", "LLM spend in USD", ["provider"], registry=r)


METRICS = _Metrics()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            payload["trace_id"] = f"{ctx.trace_id:032x}"
        for k, v in getattr(record, "extra_fields", {}).items():
            payload[k] = v
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(level)
