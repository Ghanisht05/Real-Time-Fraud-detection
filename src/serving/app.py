"""FastAPI decision service.

    POST /decide      score one transaction, return APPROVE / REVIEW / DECLINE
    POST /decide/batch same, for load testing and replay
    GET  /healthz      liveness
    GET  /readyz       readiness (models + thresholds + feature store)
    GET  /metrics      Prometheus
    GET  /policy       what is loaded right now
    GET  /drift        rolling PSI and any alerts
    GET  /decisions    recent decisions (feeds the Streamlit review queue)
    GET  /reason-codes the published adverse-action code book

The online feature-store write happens in a background task *after* the
response is serialised, so it never enters the latency budget.  The decision
itself only reads.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from core.config import get_settings
from core.logging_setup import get_logger
from core.schema import Decision, Transaction
from policy.reason_codes import all_codes
from serving import metrics
from serving.runtime import DecisionService

LOG = get_logger(__name__)

_service: DecisionService | None = None


def get_service() -> DecisionService:
    if _service is None:  # pragma: no cover - guarded by lifespan
        raise HTTPException(status_code=503, detail="decision service not ready")
    return _service


def set_service(service: DecisionService | None) -> None:
    """Injection point for tests."""
    global _service
    _service = service


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _service
    injected = _service is not None
    if not injected:
        # A service injected by a test (or an embedding process) wins: startup
        # must not silently replace it with one loaded from disk.
        try:
            _service = DecisionService.build()
        except FileNotFoundError as error:
            LOG.error("startup_failed", error=str(error))
            _service = None
    yield
    if not injected:
        _service = None


app = FastAPI(
    title="Fraud decision engine",
    version="1.0.0",
    description="Real-time card fraud decisioning with reason codes",
    lifespan=lifespan,
)


class DecisionResponse(BaseModel):
    decision: Decision
    latency_ms: float = Field(description="server-measured end-to-end latency")


@app.post("/decide", response_model=DecisionResponse)
def decide(txn: Transaction, background: BackgroundTasks) -> DecisionResponse:
    service = get_service()
    started = time.perf_counter()
    try:
        record = service.decide(txn, update_store=False)
    except Exception as error:  # pragma: no cover - defensive
        metrics.ERRORS.labels(stage="decide").inc()
        LOG.error("decision_failed", txn_id=txn.txn_id, error=str(error))
        raise HTTPException(status_code=500, detail="decision failed") from error

    # Folding this transaction into the online feature store is a write that
    # the *next* transaction needs, not this one -- so it runs after the reply.
    background.add_task(service.update_store, txn)

    LOG.info(
        "decision",
        txn_id=record.txn.txn_id,
        decision=record.decision.decision.value,
        score=round(record.decision.risk_score, 6),
        shadow_score=record.decision.shadow_risk_score,
        band=record.decision.amount_band,
        decided_by=record.decision.decided_by,
        rules=[hit.rule_id for hit in record.decision.rule_hits],
        codes=[code.code for code in record.decision.reason_codes],
        latency_ms=round(record.decision.latency.total_ms, 3),
    )
    return DecisionResponse(
        decision=record.decision, latency_ms=(time.perf_counter() - started) * 1000.0
    )


class BatchRequest(BaseModel):
    transactions: list[Transaction]


@app.post("/decide/batch")
def decide_batch(request: BatchRequest) -> dict[str, Any]:
    service = get_service()
    decisions = [service.decide(txn).decision for txn in request.transactions]
    return {"decisions": decisions, "count": len(decisions)}


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict[str, Any]:
    if _service is None:
        raise HTTPException(
            status_code=503,
            detail="models or thresholds not loaded - run `make train && make thresholds`",
        )
    return {"status": "ready", **_service.info()}


@app.get("/policy")
def policy() -> dict[str, Any]:
    return get_service().info()


@app.get("/drift")
def drift() -> dict[str, Any]:
    service = get_service()
    status = service.drift.status()
    for name, value in status["psi"].items():
        metrics.PSI_GAUGE.labels(target=name).set(value)
    for name in status["alerts"]:
        metrics.DRIFT_ALERTS.labels(target=name).inc()
    return status


@app.get("/decisions")
def decisions(limit: int = 200) -> dict[str, Any]:
    service = get_service()
    return {"decisions": service.recent_rows(limit)}


@app.get("/reason-codes")
def reason_codes() -> dict[str, str]:
    return all_codes()


@app.get("/metrics")
def prometheus_metrics() -> Response:
    return Response(content=metrics.render(), media_type="text/plain; version=0.0.4")


def main() -> None:  # pragma: no cover
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "serving.app:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
        access_log=False,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
