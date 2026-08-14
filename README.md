# Real-time fraud detection and risk decisioning engine

A streaming service that scores card authorisations and returns
**APPROVE / REVIEW / DECLINE** with machine-readable adverse-action reason
codes, on a 16GB CPU-only box, with no cloud services and no GPU.

The model is the easy part. What this project is actually about is the
engineering around it: **one feature definition materialised two ways** (DuckDB
offline for training, Redis online for serving) with a **parity test that fails
the build** if they ever disagree, point-in-time correctness enforced by a
causal leakage test, cost-based decision thresholds, a hybrid rules layer, and a
counterfactual backtest that answers "should we ship this policy change?".

> Every number below is written by a script in this repository.
> `make all && make loadtest && make drift && make backtest` regenerates the
> lot into [`reports/RESULTS.md`](reports/RESULTS.md). Nothing here is typed by
> hand.

---

## Run it

```bash
uv sync --extra dev     # or: make setup
make all                # data -> features -> train -> thresholds -> drift baseline
make demo               # stream, score, latency histogram, results
make ui                 # analyst review queue at localhost:8501
```

`make all` takes about **11 minutes** end to end on a laptop CPU (feature build 80s over 823k transactions, training ~7 min). No Docker
required: `FRAUD_REDIS_BACKEND=fake` runs an in-process Redis speaking the same
command set, and `FRAUD_BUS_BACKEND=memory` swaps Redpanda for a file-backed
topic with the same interface.

With Docker, `make up` brings up the full stack — Redpanda, Redis, the API, the
stream scorer, MLflow, Prometheus, Grafana and the Streamlit queue.

```bash
make test          # includes the feature-parity gate and the leakage tests
make backtest      # counterfactual report for configs/policy_v2.yaml
make loadtest      # latency histogram at 500 TPS
make drift         # inject a fraud-mix shift, time the detection
```

---

## Architecture

```
                    ┌──────────────────┐
                    │ simulator        │  4 injectable fraud typologies
                    │ (or IEEE-CIS)    │  + realistic legitimate traffic
                    └────────┬─────────┘
                             │ canonical Transaction
                ┌────────────┴────────────┐
                │                         │
       ┌────────▼────────┐       ┌────────▼─────────┐
       │ Redpanda topic  │       │ parquet history  │
       └────────┬────────┘       └────────┬─────────┘
                │                         │
     ┌──────────▼──────────┐   ┌──────────▼───────────┐
     │ FastAPI /decide     │   │ DuckDB offline       │
     │ + stream consumer   │   │ materialiser         │
     └──────────┬──────────┘   └──────────┬───────────┘
                │                         │
     ┌──────────▼──────────┐              │  ┌─────────────────────────┐
     │ Redis online        │◄─────────────┼──┤ features/definitions.py │
     │ materialiser        │   one registry, │ THE single source of     │
     └──────────┬──────────┘   two engines   │ truth for every feature  │
                │                         │  └─────────────────────────┘
                │              ┌──────────▼───────────┐
                │              │ OOT split, LightGBM, │
                │              │ isotonic calibration │
                │              │ MLflow               │
                │              └──────────┬───────────┘
                │                         │ artefacts
     ┌──────────▼─────────────────────────▼───────────┐
     │ policy layer                                    │
     │  rules (YAML)  +  amount-banded cost thresholds │
     │  -> decision, reason codes, rule attribution    │
     └──────────┬──────────────────────────────────────┘
                │
     ┌──────────▼──────────┐   ┌──────────────────────┐
     │ decision log        │──►│ Streamlit queue      │
     │ Prometheus metrics  │──►│ Grafana / PSI alerts │
     └─────────────────────┘   └──────────────────────┘
```

### The part that matters: one definition, two materialisers

`src/features/definitions.py` is the only place a feature name or window
exists. Two independent engines interpret that registry:

| | offline | online |
|---|---|---|
| engine | DuckDB SQL, vectorised over 800k rows | Redis, one transaction |
| velocity | cumulative bucket checkpoints + ASOF join | `HMGET` + `ZREVRANGEBYSCORE … LIMIT 0 1` |
| distinct counts | interval sweep, two cumulative counts | sorted set scored by last-seen timestamp |
| cost per window | O(1) in window length | O(1) in window length |

`tests/test_feature_parity.py` replays a held-out day through both paths —
reading features *before* each write, exactly as the service does — and asserts
every one of the **79 features** matches to float tolerance. If they diverge,
the build fails, because a model trained on numbers serving cannot reproduce is
worthless.

A 30-day window costs the same as a 1-hour window in both engines: aggregates
are computed as `running_total_before_t − running_total_at(window's left edge)`
rather than by scanning events. See [DESIGN.md](DESIGN.md) §2–3 for why, and for
what the approach costs (the window's left edge snaps to a 5-minute boundary,
identically in both engines).

---

## Results

<!-- RESULTS:START -->

**Dataset.** 822,786 transactions over 90 days, 5,758 frauds (0.700%). Out-of-time split:

| window | rows | frauds | fraud rate | period |
|---|---:|---:|---:|---|
| train | 575,950 | 4,054 | 0.704% | 2025-01-01 → 2025-03-05 |
| validation | 123,418 | 896 | 0.726% | 2025-03-05 → 2025-03-18 |
| test | 123,418 | 808 | 0.655% | 2025-03-18 → 2025-03-31 |

**Model, on the test window, scored once.**

| model | PR-AUC | ROC-AUC | recall @1% review | recall @0.1% decline | value detection | alerts per fraud |
|---|---:|---:|---:|---:|---:|---:|
| `lgbm_v1` | **0.7656** | 0.8946 | 77.7% | 15.2% | 95.7% | 2.0 |
| `logreg_v1` | **0.4774** | 0.8816 | 60.8% | 12.7% | 90.2% | 2.5 |

PR-AUC is the headline: at a 0.70% positive rate, accuracy and ROC-AUC are close to meaningless.

**Entity-leakage probe.** 100.0% of test cards were also in training, so the same recipe was trained again on a card-disjoint split: PR-AUC **0.8097** (vs 0.7656 out-of-time). The model is not simply memorising cards.

Top features by gain: `amount`, `card_amount_zscore_30d`, `card_implied_kmh_since_last_txn`, `card_km_since_last_txn`, `merchant_amount_mean_24h`, `merchant_amount_mean_7d`.

**Operating point** — expected-cost minimisation per amount band, fitted on validation, capped by analyst review capacity:

| amount band | review ≥ | decline ≥ | review rate | decline rate |
|---|---:|---:|---:|---:|
| micro | 0.119 | 0.312 | 0.02% | 0.67% |
| standard | 0.020 | 0.353 | 0.60% | 0.35% |
| high | 0.040 | 0.111 | 0.99% | 3.62% |
| premium | 0.119 | 0.312 | 0.00% | 0.00% |

![threshold sweep](reports/threshold_sweep.png)

**Rules vs model vs hybrid** (test window). `annual_saving_vs_approve_all` is expected value against approving everything:

| strategy   |   review_rate |   decline_rate |   fraud_recall |   value_detection_rate |   precision |   cost_per_txn |   annual_saving_vs_approve_all |
|:-----------|--------------:|---------------:|---------------:|-----------------------:|------------:|---------------:|-------------------------------:|
| rules_only |        0.0186 |         0.0038 |         0.0903 |                 0.0826 |      0.0264 |          71.39 |                    157,891,101 |
| model_only |        0.0027 |         0.0048 |         0.7661 |                 0.9540 |      0.6692 |         -35.16 |                  5,485,565,819 |
| hybrid     |        0.0208 |         0.0084 |         0.7723 |                 0.9598 |      0.1731 |         -30.76 |                  5,265,155,301 |

The honest reading: **the model dominates**. The hybrid buys +0.62% recall for +1.81% review rate, which at these cost assumptions costs about Rs.22 crore a year. Rules still earn their place — for deterministic patterns, for the things a model cannot be trusted to learn, and for auditability — but which rules, and at what price, is a question you answer per rule, not in aggregate:

| rule   | action   | fires on   |   fired |   frauds hit | precision   |
|:-------|:---------|:-----------|--------:|-------------:|:------------|
| R100   | APPROVE  | 23.410%    |  28,892 |           38 | 0.1%        |
| R002   | REVIEW   | 0.822%     |   1,014 |           14 | 1.4%        |
| R005   | REVIEW   | 0.794%     |     980 |           11 | 1.1%        |
| R009   | REVIEW   | 0.611%     |     754 |           23 | 3.1%        |
| R001   | DECLINE  | 0.327%     |     404 |            1 | 0.2%        |
| R006   | REVIEW   | 0.196%     |     242 |            2 | 0.8%        |
| R010   | REVIEW   | 0.190%     |     235 |           17 | 7.2%        |
| R004   | DECLINE  | 0.027%     |      33 |            0 | 0.0%        |

Best precision here is `R003` at 70.0% on 30 transactions; worst is `R900` at 0.0% on 17. A rule firing on a percent of volume at single-digit precision is a false-decline machine — which is exactly what this table exists to expose, and why the impossible-travel rule (`R002`) was demoted from DECLINE to REVIEW during tuning, after it was measured declining 2.5% of all traffic at 3% precision. `R001` (blocklisted BIN) is kept despite catching almost nothing, because it encodes a policy decision rather than a prediction.

**Latency**, in-process decision path at 90 TPS (12,498 requests):

| p50 | p90 | p95 | p99 | p99.9 | max |
|---:|---:|---:|---:|---:|---:|
| 8.20 ms | 16.33 ms | 16.72 ms | **17.75 ms** | 25.09 ms | 568.08 ms |

Budget p99 < 50 ms: **MET**.

| stage | mean | p99 |
|---|---:|---:|
| feature_fetch | 5.728 ms | 7.060 ms |
| inference | 1.929 ms | 2.859 ms |
| policy | 0.135 ms | 0.217 ms |
| reason_codes | 3.071 ms | 8.552 ms |

**The 500 TPS target is not met on this box, and the reason is measurable.** A single process sustains 90 TPS; the decision path spends 5.7 ms of its 11.0 ms in the feature store. Driving the same path with 8 threads does not help — throughput reaches only 91 TPS and p99 degrades to 106 ms, because the default local backend is `fakeredis`, an in-process Python server behind a global lock. That is a property of the laptop stand-in, not of the design: the same read is a single ~32-command pipeline that real Redis answers in well under a millisecond. `make up && make loadtest-http` runs it against real Redis and uvicorn.

**Drift.** The generator's fraud mix was shifted at `2025-01-11 00:00:16`; rolling PSI crossed the 0.2 alert threshold at `2025-01-11 00:38:21` — **38.1 minutes** of stream time.

**Backtest, policy_v2 vs policy_v1** over 274,263 transactions: 9,034 decisions changed (3.29%), +23 fraud caught (Rs.90,045), +2,221 false declines, net **Rs.-196,666,771/year** → **DO NOT SHIP**.

Full generated report, including per-decile and per-MCC breakdowns: [`reports/RESULTS.md`](reports/RESULTS.md).

<!-- RESULTS:END -->

---

## Feature families

79 features, all with explicit lookback windows, all computed identically
offline and online:

| family | examples | count |
|---|---|---|
| velocity | `card_txn_count_1h`, `merchant_amount_sum_30d` — count/sum/mean per card, device, IP, merchant over 1h/24h/7d/30d | 48 |
| deviation | `card_amount_zscore_30d` — amount against the card's own trailing distribution | 3 |
| entity fan-out | `device_distinct_card_30d`, `card_distinct_merchant_30d` | 5 |
| recency & geo | `card_seconds_since_last_txn`, `card_implied_kmh_since_last_txn` | 4 |
| time | cyclical hour-of-day and day-of-week, night flag | 5 |
| target encoding | smoothed, out-of-fold, on merchant / MCC / email domain / billing country | 4 |
| identity graph | component size, component fraud rate, two-hop neighbours | 3 |
| raw | amount, cross-border, high-risk MCC, entry mode | 7 |

The identity graph needed two non-obvious things to be useful: `email_domain`
is *not* an identity (using it merges every Gmail user into one component, so
the schema carries `email_id`), and hub suppression is mandatory — without it
the graph percolates and measured component size goes from a median of 5 to
28,919, i.e. a constant. [DESIGN.md §4](DESIGN.md).

---

## Point-in-time correctness

Three enforcement mechanisms, not three assertions of good intent:

1. **Parity test** — offline and online must agree on a held-out day.
2. **Causal leakage test** — mutate the future (amounts ×1000, labels flipped,
   devices replaced, chargebacks landed instantly), re-materialise, and assert
   every feature value *before* the cutoff is bit-identical.
3. **Chargeback lag** — a fraud label only becomes usable when the chargeback
   lands (`label_available_ts`). The graph fraud-rate feature counts only
   chargebacks that had landed before the snapshot day. Counting a chargeback on
   the day of the transaction is time travel, and it is the most common way
   graph features leak.

Validation is **out-of-time only**: earliest 70% train, next 15% validation,
final 15% test, reported once at the end. Because cards recur across windows, a
card-grouped run is trained as well so the size of the entity-memorisation
effect is a number rather than a hand-wave.

---

## Decisions, not scores

**Cost-sensitive thresholds.** The operating point minimises realised expected
cost on the validation window, subject to review capacity, fitted independently
per amount band — a ₹500 and a ₹5,00,000 transaction should not face the same
cutoff. Cost parameters live in [`configs/costs.yaml`](configs/costs.yaml)
because they are a business argument, not a constant. Isotonic calibration on
the validation window is what makes the arithmetic legitimate: expected value
multiplies probabilities by rupees, so the score has to *be* a probability.

**Rules alongside the model.** YAML predicates over the same feature registry
the model reads, so a rule and a feature cannot disagree about what "velocity"
means. Rules override the model in both directions and every override is logged
with its rule id. Priority bands are ordered so an allowlist can never release a
blocklisted BIN — that is a test, not a comment.

**Reason codes.** Every DECLINE and REVIEW carries up to three adverse-action
codes derived from SHAP contributions (`R07: Unusual transaction velocity on
this account`). LightGBM's native `pred_contrib` explains one row in about a
millisecond and runs only for non-approve decisions — 1–2% of traffic — so the
amortised p99 cost is negligible. This exists because adverse action notice
requirements are real.

---

## Operations

- **Champion/challenger** — the challenger scores every live transaction in
  shadow mode and decides none. Score deltas are exported to Prometheus.
- **Drift** — PSI per monitored feature and on the score distribution, over a
  rolling window, alerting above 0.20. `make drift` shifts the generator's fraud
  mix mid-run and reports how long detection took.
- **Backtest** — `make backtest POLICY=configs/policy_v2.yaml` replays the last
  30 days through a candidate policy and reports decisions changed, additional
  fraud caught, additional false declines and net expected-value delta, with a
  SHIP / DO NOT SHIP verdict.
- **Degraded mode** — if the model cannot be scored, the service falls back to
  rules and fails closed to REVIEW rather than silently approving.

---

## Repository layout

```
configs/          policy, costs, rules, feature and simulator definitions
src/
  core/           canonical schema, config, time helpers, logging
  simulator/      synthetic stream + four fraud typologies
  features/       definitions.py (the registry), offline.py, online.py, graph.py
  training/       OOT splits, pipeline, evaluation, model artefacts
  serving/        FastAPI service, stream consumer, load test
  policy/         rules engine, cost thresholds, decision combiner, reason codes
  monitoring/     PSI, drift simulation
  backtest/       counterfactual harness
  data/           DuckDB/parquet IO, IEEE-CIS adapter
dashboards/       Streamlit analyst queue, Grafana dashboard, Prometheus config
tests/            parity, leakage, rules, policy, API, monitoring, end-to-end
```

## Data

The default source is the simulator, so a reviewer with a clean clone can
regenerate every number in this README without a Kaggle account. It emits a
diurnal volume curve, per-card spending profiles, merchant categories, and four
injectable fraud typologies: **card testing**, **account takeover**, **merchant
collusion** and **slow bleed** (charges parked just under a known rule
threshold, which the rules layer is blind to by construction).

The simulator was deliberately made *harder* after the first pass produced a
PR-AUC of 0.995, which is fiction. Legitimate traffic now contains the same
shapes fraud does — multi-item checkout bursts, payment retries, cardholders who
travel — takeover amounts scale off the victim's own baseline instead of being
trivially large, and around a fifth of the fraud labels are friendly fraud:
chargeback abuse by the genuine cardholder, which carries a label but leaves no
transactional signature and is therefore irreducible error.

[`src/data/ieee_cis.py`](src/data/ieee_cis.py) maps the IEEE-CIS Kaggle dataset
onto the same canonical schema for anyone who has the file; the module docstring
is honest about which features degrade (no IP, no geolocation, no chargeback
timestamps).

## Limitations

Stated rather than hidden — see [DESIGN.md §13](DESIGN.md):
no online learning, no exactly-once processing, single-region single-writer
assumptions, and the challenger is promoted by a human after a backtest rather
than automatically.
