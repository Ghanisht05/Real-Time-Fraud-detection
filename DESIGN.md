# Design decisions, and what was rejected

This document is the argument behind the code. Where a decision could
reasonably have gone the other way, the alternative and the reason for
rejecting it are recorded.

---

## 1. One feature definition, two materialisers, one parity test

**Decision.** `src/features/definitions.py` is the only place a feature name or
window exists. Two materialisers interpret that registry:
`features/offline.py` generates DuckDB SQL, `features/online.py` issues Redis
commands. `tests/test_feature_parity.py` replays a held-out day through both and
fails the build on any divergence beyond float tolerance.

**Rejected: a single shared implementation.** It is the obvious way to guarantee
parity, and it is what most projects do — compute features in Python at serving
time and re-run the same Python over the history for training. It guarantees
agreement by construction, but it cannot be vectorised, so materialising 600k
rows takes minutes instead of seconds, and it forces the online path to carry
batch-shaped code. The industry answer is two implementations plus an
enforcement test, which is what is built here. The cost is honest: two
implementations *can* drift, so the test is not optional and runs in CI before
anything else.

**Rejected: a feature-store product (Feast, Tecton).** They solve exactly this
problem, and using one would replace the interesting part of the project with a
configuration file.

**Where parity is by construction rather than by test.** The identity-graph
block is published as a daily snapshot by one code path and read by both sides
(§4). That is stated rather than hidden, because a parity test that silently
compares a value against itself is worse than no test.

## 2. Windowed aggregates: cumulative checkpoints, not event scans

**Decision.** Every velocity aggregate is

```
agg(t) = running_total_before_t − running_total_at(bucket(t) − W/bucket_seconds)
```

Online, the left term is one `HMGET` and the right is one `ZREVRANGEBYSCORE …
LIMIT 0 1` against a sorted set of per-bucket checkpoints. Cost is **O(1) in the
window length**: a 30-day window costs exactly what a 1-hour window costs.

**Rejected: storing each event in a sorted set and summing the range.** This is
the tutorial approach (`ZRANGEBYSCORE` then add up the members). It is exact and
simple, and it dies on hot entities — a busy merchant has ~200k events inside a
30-day window, so a single feature read would move 200k members over the wire.

**Consequence, stated plainly.** The window's left edge snaps to a 5-minute
bucket boundary; the right edge is exact and open at `t`. A "1 hour" window is
therefore between 55 and 60 minutes of history. Both materialisers implement the
identical rule, so this is a definition, not an error. `bucket_seconds` in
`configs/features.yaml` is the dial: smaller means more precise and more Redis
keys.

## 3. Distinct counts: interval sweep, not a self-join

**Decision.** A fan-out feature ("distinct merchants on this card in 30 days")
counts, per entity, `events before t` minus `intervals already closed before t`,
where each event owns the interval until its value recurs or the window expires.
Two cumulative counts, one ASOF join.

**Rejected: the obvious correlated self-join.** It is quadratic inside an entity
partition. Measured on a 31-day slice it was **175 seconds of a 200-second
feature build**; the sweep does the same work in 7 seconds on three times the
data. Same numbers — the parity and leakage tests were the check on that.

Online the equivalent is a sorted set whose member is the counted value and
whose score is its *last-seen* timestamp, so `ZCOUNT(t−W, +inf)` is an exact
sliding-window distinct count with automatic deduplication.

## 4. Identity graph: daily snapshots, hub suppression, no intraday updates

**Decision.** The bipartite graph over (card, device, email account, IP) is
rebuilt once per UTC day from the trailing 30 days, and serving reads the
published snapshot for the current day. Intraday edges are staged and applied at
the next rebuild.

**Rejected: an incremental intraday graph.** It sounds better and it is what the
brief suggests. It cannot work: union-find has no un-merge, so a 30-day rolling
window forces a periodic rebuild anyway, and — fatally — an intraday graph makes
a feature's value depend on the *arrival order within the day*, which the offline
path cannot reproduce. That is a parity failure by construction.

**Two things the graph needed before it was useful:**

- **`email_domain` is not an identity.** Using it as a node merges every Gmail
  user into one component. The canonical schema therefore carries `email_id`
  (the account); the domain is kept for target encoding only.
- **Hub suppression.** Entity nodes above `hub_degree_cap` (shared NAT ranges,
  kiosk devices) are dropped before component labelling. Without it the graph
  percolates: measured component size went from *28,919 nodes* (essentially the
  whole portfolio, feature is a constant) to a median of 5 with a max of 49.

**Label lag is respected.** A component's fraud rate counts only chargebacks
that had *landed* before the snapshot day (`label_available_ts < D`). Counting a
chargeback the day the transaction happened would be time travel, and it is the
most common way graph features leak.

## 5. Point-in-time correctness is tested causally, not by inspection

`tests/test_leakage.py` mutates the future — amounts ×1000, labels flipped,
devices replaced, chargebacks landed instantly — re-materialises, and asserts
that every feature value *before* the cutoff is unchanged. Reading the SQL and
convincing yourself is not evidence; this is.

A tolerance of 1e-9 is allowed because changing a partition's contents changes
DuckDB's summation order. Real leakage moves values by orders of magnitude.

**Timestamps are a strict total order.** The generator guarantees globally unique
event milliseconds. Ties would force both materialisers to agree on a tie-break
rule, which is a needless source of parity bugs. Production would break ties on
`(event_ts, txn_id)`.

## 6. Target encoding: expanding-window out-of-fold

**Decision.** The published table is fitted on the training window only, using
only chargebacks that had landed by the training cutoff. Training rows are
encoded out of fold by *expanding time blocks*: block *k* is encoded from blocks
`0..k−1`.

**Rejected: K-fold out-of-fold encoding.** The standard recipe leaks future
blocks into past rows. It is defensible for i.i.d. data and wrong for a time
series.

## 7. Cost-sensitive thresholds, banded by amount

**Decision.** The operating point minimises realised expected cost on the
validation window, subject to the review rate staying inside analyst capacity,
fitted **independently per amount band**. Cost parameters live in
`configs/costs.yaml` because they are a business argument, not a constant.

**Rejected: 0.5.** It is an artefact of the sigmoid, not a decision.

**Rejected: a single global threshold.** The cost of being wrong on a ₹500
transaction and a ₹5,00,000 transaction differs by three orders of magnitude,
so one cutoff cannot be optimal for both.

**Isotonic calibration on the validation window** is what makes this legitimate:
expected-value arithmetic multiplies a probability by rupees, so the score has
to *be* a probability, not merely a good ranking.

## 8. Rules and model, with rules able to win in both directions

Rules are YAML predicates over the same feature registry the model reads, so a
rule and a model feature cannot disagree about what "velocity" means. Priority
bands: 1–9 hard declines, 10 trusted-path override, 20+ review rules, 90+
monitoring only. The ordering exists so that **an allowlist can never release a
blocklisted BIN** — that is a test, not a comment.

Every rule has a vectorised twin (`evaluate_frame`) used by the backtest and the
lift table, and a test asserts the scalar and vector paths agree row for row.

The value of the hybrid is reported as a number, not asserted: see the
rules-only / model-only / hybrid table in `reports/hybrid_lift.md`.

## 9. Reason codes: SHAP, but only where they are needed

LightGBM's native `pred_contrib` (C++ TreeSHAP) explains one row in about a
millisecond, and it runs **only for non-approve decisions** — 1–2% of traffic —
so the amortised cost on the p99 path is negligible. `ReasonCodeEngine(mode=
"weights")` is the documented fallback if that ever stops being true.

Contributions are mapped to a fixed adverse-action code book rather than raw
feature names, deduplicated by code, because "R07: unusual transaction velocity
on this account" is what a customer is entitled to receive and
`card_amount_sum_24h` is not.

## 10. The write path is off the latency budget

The decision only reads. Folding the transaction into the online store is what
the *next* transaction needs, so it runs in a FastAPI background task after the
response is serialised, and uses atomic `HINCRBY`/`HINCRBYFLOAT` so concurrent
writers on the same entity stay correct.

## 11. Runs without Docker, identically

`FRAUD_REDIS_BACKEND=fake` runs an in-process Redis speaking the same command
set; `FRAUD_BUS_BACKEND=memory` swaps Redpanda for a file-backed topic with the
same interface. Nothing above the store or bus knows which one it has. This is
what lets the parity test — the most important test in the repo — run on any
laptop and in CI with no services.

## 12. Data: synthetic by default, IEEE-CIS supported

The brief prefers IEEE-CIS. It cannot be redistributed and needs Kaggle
credentials, so a reviewer would be blocked at step one. The default source is
the simulator: it produces the same canonical schema, it contains the four
typologies a static dataset does not, and — the actual reason — it lets every
number in the README be regenerated from a clean clone. `src/data/ieee_cis.py`
maps the Kaggle columns onto the same schema for anyone who has the file.

**The simulator was deliberately made harder.** The first version produced
PR-AUC 0.995, which is fiction. Legitimate traffic now contains the same
*shapes* fraud does — multi-item checkout bursts, payment retries, cardholders
who travel — takeover amounts scale off the victim's own baseline rather than
being trivially large, and ~20% of the fraud labels are friendly fraud:
chargeback abuse by the genuine cardholder, which carries a label but no
transactional signature and is therefore irreducible error. A synthetic dataset
without an irreducible component always yields implausible metrics.

## 13. What this project does not do

- **No online learning.** Models are retrained offline and promoted as
  artefacts. Live-updating a fraud model is how you get poisoned.
- **No PII.** Entity identifiers are opaque tokens throughout.
- **No exactly-once processing.** The feature store is idempotent per
  `txn_id` only to the extent the caller makes it so; a real deployment needs
  a dedupe key on the consumer.
- **Single-region, single-writer assumptions.** Cross-region Redis replication
  lag would break the read-then-write ordering the parity argument depends on.
- **The challenger never decides.** Promotion is a manual, backtested decision
  (`make backtest`), not an automatic one.
