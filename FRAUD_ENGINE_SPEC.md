# Project Spec: Real-Time Fraud Detection & Risk Decisioning Engine

> Paste this into Claude Code as the opening prompt, or save it in the repo root and reference it with `@FRAUD_ENGINE_SPEC.md`.

---

## Role and objective

You are a senior ML platform engineer who has shipped production risk systems at a payments company. I am building a portfolio project that must survive scrutiny from interviewers at American Express, Google, and Microsoft. Assume the reviewer has seen a hundred Kaggle-notebook fraud projects and is bored of them. The differentiator is **systems engineering around the model**, not the model itself.

Build a real-time fraud detection and risk decisioning engine: a streaming service that scores card transactions in under 50ms p99 and returns an APPROVE / REVIEW / DECLINE decision with machine-readable reason codes.

## Hard constraints

- **Hardware**: must run end-to-end on a 16GB Linux box, CPU-only. No GPU. No Spark, no managed cloud services, no paid APIs.
- **Reproducibility**: `docker compose up` + `make demo` brings up the full stack and replays traffic. A reviewer with zero context must see it working in under 10 minutes.
- **Python 3.11**, `uv` for dependency management, typed with mypy strict on `src/`.
- Every claim in the README must be backed by a script in the repo that regenerates the number. No hand-written metrics.

## Stack (use exactly this unless you have a strong argument)

| Layer | Choice | Why |
|---|---|---|
| Stream bus | Redpanda (Kafka API, single binary) | Kafka semantics without JVM/Zookeeper overhead |
| Online feature store | Redis (hashes + sorted sets for time windows) | Sub-ms reads, sorted sets give sliding windows for free |
| Offline store / analytics | DuckDB + Parquet | Columnar, in-process, no cluster |
| Model | LightGBM (primary), Logistic Regression (baseline) | GBDTs beat deep nets on tabular fraud; also fast to explain |
| Serving | FastAPI + uvicorn, async | |
| Explainability | SHAP TreeExplainer | |
| Experiment tracking | MLflow (local file backend) | |
| Observability | Prometheus + Grafana, structlog JSON logs | |
| Analyst UI | Streamlit | Speed over polish; this is not the point of the project |

## Data

Primary: **IEEE-CIS Fraud Detection** (Kaggle, ~590k transactions, 434 columns, includes device/email/card identity fields). Prefer this over the ULB `creditcard.csv` — PCA-anonymised V1..V28 features make real feature engineering impossible, which is exactly the crutch that makes most portfolio projects worthless.

Also build a **synthetic transaction generator** (`src/simulator/`) that emits a realistic live stream: diurnal volume curve, per-card spending profiles, merchant categories, and four injectable fraud typologies:

1. **Card testing** — burst of small-value auths on the same card/device across many merchants
2. **Account takeover** — sudden shift in device fingerprint + shipping address + spend velocity
3. **Merchant collusion** — one merchant with anomalously high approval-then-chargeback rate
4. **Slow bleed** — low-value charges just under a known rule threshold, repeated over weeks

The simulator matters: it lets you demonstrate detection of patterns the static dataset does not contain, and it is the thing that makes the demo watchable.

## Non-negotiable technical requirements

These are the parts that make this project credible. Do not cut them.

### 1. Point-in-time correctness (the single most important requirement)

Feature computation must use **one code path** shared by offline training and online serving. Write feature definitions once in `src/features/definitions.py`; the offline path materialises them over DuckDB, the online path materialises them over Redis.

Ship a **parity test** (`tests/test_feature_parity.py`) that replays a held-out day through both paths and asserts every feature value matches to within float tolerance. If they diverge, the build fails.

Ship a **leakage test** that asserts no feature at time `t` uses any row with timestamp `>= t`, including the label.

### 2. Feature engineering

Implement at least these families, all with explicit lookback windows:

- **Velocity**: count / sum / mean amount per card, per device, per IP over 1h / 24h / 7d / 30d
- **Deviation**: current amount as a z-score against the card's own trailing distribution
- **Entity fanout**: distinct cards per device, distinct devices per card, distinct merchants per card
- **Categorical risk encoding**: smoothed target encoding on merchant / MCC / email domain / billing country, fit **only on the training window** with out-of-fold encoding to avoid leakage
- **Time**: hour-of-day and day-of-week as cyclical features, time-since-last-transaction on the card
- **Graph features**: build a bipartite graph over (card, device, email, IP) within a rolling 30-day window; emit connected-component size, component fraud rate, and 2-hop neighbour count. Use `networkx` offline and an incremental union-find in Redis online.

### 3. Validation done correctly

- **Out-of-time split only.** Train on the earliest 70% of the timeline, validate on the next 15%, test on the final 15%. Never random-shuffle. Never k-fold across time.
- If cards appear in multiple splits, additionally report a **grouped** split by card to quantify entity leakage.
- Report on the **test window only**, once, at the end.

### 4. Metrics that reflect the business, not the leaderboard

Accuracy and plain ROC-AUC are near-useless at 0.5% positive rate. Report:

- **PR-AUC** as the headline discrimination metric
- **Recall @ 1% review rate** and **@ 0.1% decline rate** — the operational question is "given my fraud team can review 1% of volume, what fraction of fraud do I catch?"
- **Value Detection Rate**: fraud rupees blocked ÷ total fraud rupees. Catching one ₹2L fraud beats catching fifty ₹200 frauds.
- **Alert-to-fraud ratio** at the operating point
- Precision/recall curves broken out by amount decile and by merchant category, to expose where the model is weak

### 5. Cost-sensitive threshold selection

Do not use 0.5. Build `src/policy/threshold.py` that optimises expected value:

```
E[cost] = P(fraud) x amount x chargeback_multiplier      # missed fraud
        + P(legit) x amount x margin x friction_rate      # false decline
        + review_cost x P(routed_to_review)
```

Make the cost parameters a config file. Produce a chart sweeping thresholds against expected annual loss, and justify the chosen operating point from that chart. Support **amount-banded thresholds** (a ₹500 transaction and a ₹5,00,000 transaction should not face the same cutoff).

### 6. Hybrid rules + ML

Real risk engines are not pure ML. Build a small declarative rules engine (YAML-defined predicates) that runs alongside the model:

- Hard declines for deterministic patterns (blocklisted BIN, impossible travel, velocity ceiling breach)
- Rules can override the model in both directions, and every override is logged with the rule ID
- The policy layer combines rule verdicts + model score + amount band into the final decision

Then quantify it: report lift from rules alone, model alone, and the hybrid. This comparison is a strong interview talking point.

### 7. Reason codes

For every DECLINE or REVIEW, return the top 3 SHAP contributors mapped to human-readable adverse-action codes (`"R07: Unusual transaction velocity on this card"`). Precompute the mapping; do not run SHAP synchronously in the hot path if it breaks the latency budget — cache or approximate, and document the tradeoff.

This exists because adverse action notice requirements are real in consumer credit, and knowing that puts you ahead of most candidates.

### 8. Latency budget

Target **p99 < 50ms** end to end (HTTP in → decision out). Instrument each stage separately: feature fetch, model inference, policy evaluation, logging. Ship a `locust` or `k6` load test at 500 TPS and put the resulting latency histogram in the README. If you miss the target, say so and explain what dominated.

### 9. Champion–challenger and drift

- Serve two models simultaneously; the challenger scores in shadow mode and logs but does not decide
- Compare champion vs challenger on the same live traffic
- Compute **PSI** per feature and on the score distribution, on a rolling window; alert when PSI > 0.2
- Simulate drift by shifting the generator's fraud mix mid-run, and show the monitor catching it

### 10. Replay / backtest harness

`make backtest POLICY=configs/policy_v2.yaml` replays the last 30 days of stored transactions through a candidate policy and outputs a counterfactual report: decisions changed, additional fraud caught, additional false declines, net expected value delta. This answers "should we ship this change?" — which is the actual question risk teams ask.

## Repository layout

```
fraud-engine/
├── README.md                 # architecture diagram, benchmark table, demo GIF, design tradeoffs
├── DESIGN.md                 # decisions and rejected alternatives, with reasoning
├── docker-compose.yml
├── Makefile                  # demo, train, backtest, loadtest, test
├── configs/                  # policy, costs, feature definitions, rules
├── src/
│   ├── simulator/            # synthetic stream + fraud typology injection
│   ├── features/             # shared definitions, offline + online materialisers
│   ├── training/             # pipeline, OOT splitter, MLflow logging
│   ├── serving/              # FastAPI decision service
│   ├── policy/               # rules engine, thresholds, decision combiner
│   ├── monitoring/           # PSI, drift alerts, metrics exporters
│   └── backtest/
├── dashboards/               # Streamlit analyst review queue + Grafana JSON
├── notebooks/                # EDA only, not the deliverable
└── tests/                    # includes feature parity + leakage tests
```

## Build order — implement in slices, verify each before continuing

Do **not** attempt this in one pass. After each slice, stop and report what was built, what was tested, and what number the test produced. I will confirm before you proceed.

| Slice | Deliverable | Definition of done |
|---|---|---|
| 1 | Repo skeleton, docker-compose, Makefile, CI | `make test` green on empty suite; all services healthy |
| 2 | Transaction simulator + Redpanda producer | 500 TPS sustained; typologies visible in an EDA notebook |
| 3 | Offline feature pipeline over DuckDB | Feature table materialised; leakage test passes |
| 4 | Training pipeline, OOT split, baseline LR + LightGBM | PR-AUC logged to MLflow; test-set report generated |
| 5 | Online feature materialiser in Redis | **Parity test passes** — this is the gate |
| 6 | FastAPI decision service, model loaded | Returns a decision; p50 latency measured |
| 7 | Rules engine + policy layer + cost-based thresholds | Threshold sweep chart; hybrid vs model-only lift table |
| 8 | SHAP reason codes | Top-3 codes on every non-approve decision |
| 9 | Load test + latency optimisation | p99 histogram in README; budget met or explained |
| 10 | Monitoring, PSI drift, champion–challenger | Injected drift detected within N minutes |
| 11 | Backtest harness | Counterfactual report for a policy change |
| 12 | Streamlit analyst queue, README, demo GIF | A stranger can run it and understand it |

## Working rules for you

- Ask me before making any decision that changes the architecture. Do not silently substitute libraries.
- Write the test before the implementation for anything touching feature correctness.
- Never fabricate a metric. If a number is not produced by a script in this repo, it does not go in the README.
- Prefer boring, readable code over clever code. An interviewer will read this.
- Commit after each slice with a message describing what was verified.

## Start here

Read this spec back to me in your own words, list every assumption you are making, flag anything you think is wrong or over-scoped, and propose the exact file list for Slice 1. Do not write code yet.
