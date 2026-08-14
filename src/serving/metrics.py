"""Prometheus instrumentation.

Every stage of the hot path is timed separately, because "the p99 is 40ms" is
useless without knowing which stage owns it.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REGISTRY = CollectorRegistry(auto_describe=True)

# Latency buckets are tight below the 50 ms budget and coarse above it.
LATENCY_BUCKETS = (
    0.001,
    0.002,
    0.003,
    0.005,
    0.008,
    0.010,
    0.015,
    0.020,
    0.025,
    0.030,
    0.040,
    0.050,
    0.075,
    0.100,
    0.250,
    0.500,
    1.0,
)

DECISION_LATENCY = Histogram(
    "fraud_decision_latency_seconds",
    "End-to-end decision latency (HTTP in -> decision out)",
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)

STAGE_LATENCY = Histogram(
    "fraud_stage_latency_seconds",
    "Per-stage latency inside the decision path",
    labelnames=("stage",),
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)

DECISIONS = Counter(
    "fraud_decisions_total",
    "Decisions returned, by outcome and what decided them",
    labelnames=("decision", "decided_by", "band"),
    registry=REGISTRY,
)

RULE_HITS = Counter(
    "fraud_rule_hits_total",
    "Rule evaluations that matched",
    labelnames=("rule_id", "action"),
    registry=REGISTRY,
)

SCORE_HISTOGRAM = Histogram(
    "fraud_risk_score",
    "Distribution of the champion risk score",
    buckets=tuple(round(0.05 * index, 2) for index in range(21)),
    labelnames=("model",),
    registry=REGISTRY,
)

ERRORS = Counter(
    "fraud_errors_total",
    "Errors on the decision path",
    labelnames=("stage",),
    registry=REGISTRY,
)

CHAMPION_CHALLENGER_DELTA = Histogram(
    "fraud_champion_challenger_delta",
    "champion score minus challenger score on the same live traffic",
    buckets=(-1.0, -0.5, -0.25, -0.1, -0.05, -0.01, 0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0),
    registry=REGISTRY,
)

PSI_GAUGE = Gauge(
    "fraud_psi",
    "Population stability index on the rolling window",
    labelnames=("target",),
    registry=REGISTRY,
)

DRIFT_ALERTS = Counter(
    "fraud_drift_alerts_total",
    "PSI breaches of the alert threshold",
    labelnames=("target",),
    registry=REGISTRY,
)

FEATURE_STORE_UPDATES = Counter(
    "fraud_feature_store_updates_total",
    "Transactions folded into the online feature store",
    registry=REGISTRY,
)


def render() -> bytes:
    return generate_latest(REGISTRY)
