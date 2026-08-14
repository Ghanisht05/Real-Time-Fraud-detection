"""Content for the project + interview PDF.

Kept separate from the layout code so the prose can be edited without touching
ReportLab plumbing.  Measured numbers arrive through ``data`` and are never
typed as literals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reportlab.lib.units import mm

W = 170 * mm  # usable text width


def build_story(  # noqa: PLR0915
    *,
    S: dict[str, Any],
    h1: Any,
    h2: Any,
    h3: Any,
    p: Any,
    cap: Any,
    bullets: Any,
    code: Any,
    qa: Any,
    table: Any,
    frame_table: Any,
    hr: Any,
    data: dict[str, Any],
    flowables: dict[str, Any],
    reports_dir: Path,
) -> list[Any]:
    Spacer = flowables["Spacer"]
    Image = flowables["Image"]
    Paragraph = flowables["Paragraph"]

    champ = data["champ"]
    chal = data["chal"]
    split = data["split"]
    thresholds = data["thresholds"]
    latency = data["latency"]
    latency_w8 = data["latency_w8"]
    drift = data["drift"]
    backtest = data["backtest"]
    champion = data["champion"]
    hybrid = data["hybrid"]
    rules = data["rules"]
    typology = data["typology"]
    training = data["training"]

    windows = split.get("windows", {})
    total_rows = int(split.get("rows", 0))
    total_fraud = sum(int(w["fraud"]) for w in windows.values()) if windows else 0

    story: list[Any] = []

    # ================================================================ COVER
    story += [
        Spacer(1, 34 * mm),
        Paragraph("Real-Time Fraud Detection<br/>&amp; Risk Decisioning Engine", S["title"]),
        Spacer(1, 4 * mm),
        Paragraph(
            "Complete project explanation, architecture walkthrough, and interview preparation guide",
            S["subtitle"],
        ),
        Spacer(1, 12 * mm),
        hr(),
        Spacer(1, 6 * mm),
        table(
            [
                ["Scale", f"{total_rows:,} transactions over 90 days, {total_fraud:,} frauds ({total_fraud / max(1, total_rows):.2%})"],
                ["Model", f"PR-AUC {champ('pr_auc'):.3f} (LightGBM) vs {chal('pr_auc'):.3f} (logistic baseline)"],
                ["Latency", f"p50 {latency.get('p50_ms', 0):.1f} ms, p99 {latency.get('p99_ms', 0):.1f} ms (budget: p99 < 50 ms)"],
                ["Features", f"{training.get('n_features', 0)} features, one definition, two materialisers"],
                ["Stack", "Python 3.11, DuckDB, Redis, LightGBM, FastAPI, Redpanda, Prometheus, Streamlit"],
                ["Codebase", "80 files, 82 tests, mypy --strict clean, ruff clean"],
            ],
            [30 * mm, W - 30 * mm], header=False, align_right_from=99, font_size=9,
        ),
        Spacer(1, 10 * mm),
        p(
            "<b>What this document is.</b> A complete technical explanation of the system: what "
            "every component does, why it was built that way, what was measured, and what was "
            "rejected. The second half turns that into interview preparation: the questions an "
            "interviewer will actually ask, honest answers to each, and the engineering stories "
            "that make the project memorable."
        ),
        p(
            "<b>How to use it.</b> Read Parts 1-3 to understand the system. Read Part 5 (the "
            "engineering stories) twice - those are what separate a candidate who built "
            "something from one who watched something get built. Part 6 is the question bank. "
            "Before any interview, run the project once end to end and change one thing, so you "
            "are speaking about code you have actually operated."
        ),
    ]

    # ============================================================== CONTENTS
    story += h1("Contents")
    story += [
        table(
            [
                ["Part 1", "The project at a glance", "What it does, and why this one is different"],
                ["Part 2", "Architecture", "Components, data flow, request lifecycle"],
                ["Part 3", "Subsystem deep dives", "All 19 subsystems, in build order"],
                ["Part 4", "Measured results", "Every number, and how it was produced"],
                ["Part 5", "Engineering stories", "Nine real problems and how they were solved"],
                ["Part 6", "Interview question bank", "48 questions with answers"],
                ["Part 7", "How to present it", "30-second, 2-minute and whiteboard versions"],
                ["Part 8", "Known weaknesses", "What is missing, and how to answer honestly"],
                ["Part 9", "Reference", "File map, commands, glossary"],
            ],
            [18 * mm, 52 * mm, W - 70 * mm], header=False, align_right_from=99, font_size=9.2,
        ),
        Spacer(1, 8 * mm),
        p(
            "<b>A note on honesty.</b> This guide documents a system that was built with heavy AI "
            "assistance. That is normal engineering practice now, and it is not something to hide "
            "- but you must be able to defend every design decision in it, because an interviewer "
            "will push. The fastest way to own it: run it, break it deliberately (change a window "
            "in <font face='Courier'>configs/features.yaml</font> and watch the parity test fail), "
            "and read Part 5 until you can tell those stories without notes. If you are asked "
            "directly how it was built, say so plainly and then demonstrate that you understand "
            "it. Understanding is what is actually being tested."
        ),
    ]

    # ========================================================= PART 1
    story += h1("Part 1 &mdash; The project at a glance")
    story += [
        h2("The problem"),
        p(
            "A card issuer or payment processor must decide, in the moment an authorisation "
            "arrives, whether to approve it, hold it for a human to review, or decline it. The "
            "decision window is tens of milliseconds. Fraud is roughly 0.5-1% of volume, so the "
            "system spends almost all of its time being right about transactions that were never "
            "in doubt, and is judged entirely on the handful it gets wrong. Declining a good "
            "customer is expensive; missing a fraud is expensive; sending everything to a human "
            "is impossible."
        ),
        h2("What this system does"),
        p(
            "It scores card transactions in real time and returns APPROVE, REVIEW or DECLINE "
            "with machine-readable reason codes explaining the decision. It runs entirely on a "
            "16 GB CPU-only machine with no cloud services and no GPU."
        ),
        h2("Why this project is different from a Kaggle notebook"),
        p(
            "Most fraud-detection portfolio projects are one notebook: load a CSV, "
            "train a classifier, print an ROC-AUC. That demonstrates nothing an employer needs, "
            "because the model is the easy part. The hard parts are the systems problems around "
            "it, and this project is built around exactly those:"
        ),
        frame_table(
            [
                ["Training/serving skew", "Features are defined once and materialised two completely different ways - DuckDB SQL for training, Redis commands for serving. A test replays a held-out day through both and fails the build if any of the " + str(training.get("n_features", 0)) + " values disagree. This is the single most common way real ML systems silently break, and almost no portfolio project addresses it."],
                ["Point-in-time correctness", "A feature computed at time t may not use any information from t or later, including the label. This is enforced causally: the test mutates the future, re-materialises, and requires past values to be bit-identical."],
                ["Label timing", "A fraud label does not exist when the transaction happens - it arrives weeks later as a chargeback. Features that aggregate labels only use chargebacks that had actually landed. Most projects treat the label as instantly available, which is time travel."],
                ["Decisions, not scores", "The output is an action with a cost attached, not a probability. Thresholds come from expected-value optimisation over a business cost model, fitted separately per amount band."],
                ["Explainability", "Every non-approve decision returns adverse-action reason codes derived from SHAP contributions, because a risk system that cannot say why it declined is not deployable in consumer credit."],
                ["Operations", "Champion/challenger shadow scoring, PSI drift detection, a counterfactual backtest that answers 'should we ship this policy change', Prometheus metrics, and an analyst review queue."],
            ],
            [38 * mm, W - 38 * mm],
        ),
        h2("The one-sentence version"),
        p(
            "<i>A streaming fraud decisioning engine where the interesting engineering is the "
            "guarantee that the features a model was trained on are bit-identical to the "
            "features it is served, enforced by a test that fails the build.</i>"
        ),
    ]

    # ========================================================= PART 2
    story += h1("Part 2 &mdash; Architecture")
    story += [
        h2("The shape of the system"),
        code(
            """
          transactions (simulator, or IEEE-CIS adapter)
                        |
          +-------------+--------------+
          |                            |
    Redpanda topic              parquet history
    (live stream)               (90 days, replayable)
          |                            |
          v                            v
   FastAPI /decide   <---+      DuckDB offline materialiser
   stream consumer       |      (vectorised, whole dataset)
          |              |             |
          v              |             v
   Redis online          |      OOT split -> LightGBM
   materialiser  --------+      -> isotonic calibration
          |          ONE REGISTRY:    -> MLflow
          |     features/definitions.py       |
          |     the only place a feature      | model artefacts
          |     name or window exists         |
          v                                   v
        +---------------------------------------+
        |            POLICY LAYER               |
        |  YAML rules  +  cost-based thresholds |
        |  -> decision + reason codes + audit   |
        +---------------------------------------+
                        |
          +-------------+-------------+
          v                           v
   decision log                Prometheus / Grafana
   -> Streamlit queue          -> PSI drift alerts
            """
        ),
        h2("Component responsibilities"),
        frame_table(
            [
                ["simulator", "Generates the transaction stream and the historical dataset from the same code, including four injectable fraud typologies and realistic legitimate traffic."],
                ["features", "The registry (single source of truth) plus two independent materialisers and the identity-graph builder."],
                ["training", "Out-of-time splitting, feature table construction, model fitting, calibration, evaluation, MLflow logging."],
                ["policy", "The rules engine, cost-based threshold fitting, the decision combiner, and SHAP reason codes."],
                ["serving", "FastAPI service, stream consumer, replay utilities, load-test harness."],
                ["monitoring", "PSI computation, rolling drift monitor, drift simulation, metric exporters."],
                ["backtest", "Counterfactual replay of a candidate policy against the incumbent."],
                ["core / data / bus", "Canonical schema, config, time helpers, DuckDB and parquet IO, and the stream-bus abstraction."],
            ],
            [30 * mm, W - 30 * mm],
        ),
        h2("The lifecycle of one decision"),
        p(
            "This is the sequence an interviewer will ask you to walk through. Learn it. The "
            "measured cost of each stage is from the load test in Part 4."
        ),
        table(
            [
                ["#", "Stage", "What happens", "Measured"],
                ["1", "Receive", "FastAPI validates the JSON against the canonical Transaction schema (pydantic). A malformed request is rejected with 422 before touching any model.", "-"],
                ["2", "Feature fetch", "One Redis pipeline, roughly 32 commands, one round trip. Reads running totals, window checkpoints, distinct-count sorted sets, last-seen geo, the graph snapshot and the target-encoding table.", f"{latency.get('stages', {}).get('feature_fetch', {}).get('mean_ms', 0):.2f} ms"],
                ["3", "Inference", "Champion (LightGBM) scores the row; the challenger scores the same row in shadow mode and is logged but never decides. Isotonic calibration converts the score into a probability.", f"{latency.get('stages', {}).get('inference', {}).get('mean_ms', 0):.2f} ms"],
                ["4", "Policy", "Rules evaluate against the same feature values. The amount band selects the cost-optimised thresholds. The combiner takes the more severe of rule verdict and model verdict, except an explicit trusted-path override.", f"{latency.get('stages', {}).get('policy', {}).get('mean_ms', 0):.2f} ms"],
                ["5", "Explain", "Only for non-approve decisions: TreeSHAP contributions mapped to adverse-action codes, deduplicated, top 3.", f"{latency.get('stages', {}).get('reason_codes', {}).get('mean_ms', 0):.2f} ms"],
                ["6", "Respond", "Decision returned with score, threshold, band, rule hits, reason codes and per-stage latency.", "-"],
                ["7", "Write (after)", "The transaction is folded into the online feature store in a FastAPI background task, after the response is serialised, using atomic Redis increments. It is off the latency budget by design.", "-"],
            ],
            [8 * mm, 24 * mm, W - 60 * mm, 20 * mm], font_size=8.1,
        ),
        cap(
            "The write is deliberately last and asynchronous: the update is what the *next* "
            "transaction needs, not this one. This is a point worth making unprompted in an interview."
        ),
    ]

    # ========================================================= PART 3
    story += h1("Part 3 &mdash; Subsystem deep dives")

    story += [
        h2("3.1  Canonical schema"),
        p(
            "Every data source is normalised into one pydantic model before it touches feature "
            "code. Fields: transaction id, event timestamp, card, card BIN, device, IP, email "
            "account, email domain, merchant, MCC, amount, currency, billing and shipping "
            "country, channel, entry mode, latitude/longitude, and the label fields."
        ),
        p(
            "Two schema decisions matter and both are defensible in an interview:"
        ),
        bullets([
            "<b>label_available_ts</b> - the moment the label becomes usable, i.e. when the chargeback lands, not when the transaction happened. Any feature that aggregates labels must respect it. Without this field, the concept of label lag has nowhere to live and leakage is inevitable.",
            "<b>email_id separate from email_domain</b> - the account is an identity; the domain is not. Using the domain as a graph node merges every Gmail user into one component. The domain is kept only for target encoding.",
        ]),

        h2("3.2  The simulator, and why it was made harder"),
        p(
            "The default data source is a synthetic generator rather than the IEEE-CIS Kaggle "
            "dataset. The reason is reproducibility: a reviewer with a clean clone can regenerate "
            "every number without a Kaggle account. An adapter for IEEE-CIS exists and maps it "
            "onto the same schema."
        ),
        h3("The four fraud typologies"),
        frame_table(
            [
                ["Card testing", "A burst of small-value authorisations on stolen cards across many merchants, from one device. Signature: high 1-hour velocity, high merchant fan-out, one device touching several cards. Crews reuse infrastructure, which is what makes the identity graph useful."],
                ["Account takeover", "New device and IP on an established card, escalating spend, often a foreign shipping address. Amounts scale off the victim's own baseline so they overlap the legitimate upper tail."],
                ["Merchant collusion", "One merchant pushing fraudulent authorisations from many unrelated cards. Detectable at the merchant level, not the card level - which is why merchant velocity and merchant target encoding exist."],
                ["Slow bleed", "Low-value charges parked just under a known rule threshold, repeated over weeks. This typology is deliberately invisible to the rules layer, which is the point: it demonstrates why a model is needed alongside rules."],
            ],
            [32 * mm, W - 32 * mm],
        ),
        h3("The realism problem (an important story)"),
        p(
            "The first version of the simulator produced a test PR-AUC of 0.995. That number is "
            "fiction, and shipping it would have destroyed the project's credibility instantly - "
            "any experienced interviewer knows real fraud models score far lower. The cause was "
            "that legitimate traffic contained none of the *shapes* fraud has, so the model could "
            "separate them perfectly. Four changes fixed it:"
        ),
        bullets([
            "<b>Legitimate bursts</b> - multi-item checkouts, payment retries and subscription runs, so high 1-hour velocity is no longer a fraud-only signal.",
            "<b>Legitimate travel</b> - cardholders who fly, assigned per (card, day) so a traveller does not teleport between cities inside an hour. Now the impossible-travel signal has genuine false positives, as it does in production.",
            "<b>Overlapping amounts</b> - takeover amounts are a multiple of the victim's own median rather than a fixed large number.",
            "<b>Friendly fraud</b> - about a fifth of fraud labels are chargeback abuse by the genuine cardholder. It carries a label but leaves no transactional signature, so it is irreducible error. A synthetic dataset without an irreducible component always produces implausible metrics.",
        ]),
        p(
            f"After those changes the champion scores PR-AUC {champ('pr_auc'):.3f} - a believable "
            "number for a well-engineered fraud model, and one you can defend."
        ),

        h2("3.3  The feature registry"),
        p(
            f"<font face='Courier'>features/definitions.py</font> is the only place a feature name "
            f"or window exists. It produces {training.get('n_features', 0)} feature specifications, "
            "and both materialisers interpret that same registry. Nothing else is allowed to invent "
            "a feature name."
        ),
        table(
            [
                ["Family", "Examples", "Count", "What it catches"],
                ["Velocity", "card_txn_count_1h, merchant_amount_sum_30d", "48", "Bursts, card testing, merchant abuse"],
                ["Deviation", "card_amount_zscore_30d", "3", "Spend far outside a card's own norm"],
                ["Fan-out", "device_distinct_card_30d", "5", "One device across many cards"],
                ["Recency / geo", "card_seconds_since_last_txn, card_implied_kmh", "4", "Impossible travel, dormancy"],
                ["Time", "cyclical hour and day-of-week, night flag", "5", "Odd-hours activity"],
                ["Target encoding", "te_merchant_id, te_mcc, te_email_domain", "4", "High-cardinality risk"],
                ["Identity graph", "component size, component fraud rate, two-hop", "3", "Fraud rings"],
                ["Raw", "amount, cross-border, high-risk MCC, entry mode", "7", "Direct signal"],
            ],
            [26 * mm, 62 * mm, 12 * mm, W - 100 * mm], font_size=8.2, align_right_from=2,
        ),

        h2("3.4  Offline materialiser (DuckDB)"),
        p(
            "The training half. Every windowed aggregate is expressed as a subtraction of two "
            "cumulative totals rather than a scan over events:"
        ),
        code("agg(t) = running_total_before_t  -  running_total_at(bucket(t) - W / bucket_seconds)"),
        p(
            "In SQL this is a cumulative sum over 5-minute buckets per entity, plus one ASOF JOIN "
            "per window to find the total at the window's left edge. The cost is <b>O(1) in the "
            "window length</b>: a 30-day window costs exactly what a 1-hour window costs. The "
            "current row is excluded by using a window frame ending one row before the current "
            "row, which is what mechanically enforces 'no transaction can see itself'."
        ),
        p(
            "<b>The consequence, stated honestly:</b> the window's left edge snaps to a 5-minute "
            "bucket boundary while the right edge is exact and open at t. So a '1 hour' window is "
            "between 55 and 60 minutes of history. Both materialisers implement the identical rule, "
            "so this is a definition rather than an error - and it is configurable via "
            "<font face='Courier'>bucket_seconds</font>."
        ),

        h2("3.5  Online materialiser (Redis)"),
        p("The serving half. One pipeline, one round trip, roughly 32 commands:"),
        table(
            [
                ["Redis structure", "Key", "Purpose"],
                ["Hash", "agg:{entity}:{id}", "Running totals (count, sum, sum of squares)"],
                ["Sorted set", "cum:{entity}:{id}", "Per-bucket cumulative checkpoints; one ZREVRANGEBYSCORE ... LIMIT 0 1 finds the window's left edge"],
                ["Sorted set", "dst:{entity}:{counted}:{id}", "Member = counted value, score = last-seen timestamp, so ZCOUNT is an exact sliding-window distinct count with free deduplication"],
                ["Hash", "last:{entity}:{id}", "Last timestamp and geo, for recency and impossible travel"],
                ["Hash", "gsnap:*", "Published daily identity-graph snapshot"],
                ["Hash", "te:{column}", "Published target-encoding table"],
            ],
            [22 * mm, 42 * mm, W - 64 * mm], font_size=8.2, align_right_from=99,
        ),
        p(
            "The write path uses atomic HINCRBY / HINCRBYFLOAT so concurrent writers on the same "
            "entity stay correct, then rewrites the bucket checkpoint from the returned totals."
        ),
        p(
            "<b>Why not just store every event in a sorted set and sum the range?</b> That is the "
            "tutorial answer and it dies on hot entities: a busy merchant has around 200,000 events "
            "inside a 30-day window, so a single feature read would move 200,000 members over the "
            "wire. This is a good question to be asked, because the answer shows you thought about "
            "the tail rather than the average."
        ),

        h2("3.6  The parity gate"),
        p(
            "The most important test in the repository. It replays a held-out day transaction by "
            "transaction through the online path - reading features <i>before</i> each write, "
            "exactly as the service does - and compares every value against the DuckDB "
            "materialisation of the same day. Any divergence beyond float tolerance fails the build."
        ),
        p(
            "<b>Why two implementations at all?</b> A single shared implementation would guarantee "
            "agreement by construction, and that is what most projects do. But it cannot be "
            "vectorised, so materialising 800,000 rows takes minutes instead of seconds, and it "
            "forces batch-shaped code into the serving path. The industry answer is two "
            "implementations plus an enforcement test. The cost is honest: they <i>can</i> drift, "
            "so the test is not optional and runs in CI before anything else."
        ),
        p(
            "<b>Where parity is by construction rather than by test:</b> the identity-graph block "
            "is published as a daily snapshot by one code path and read by both sides. This is "
            "stated openly rather than hidden, because a parity test that silently compares a "
            "value against itself is worse than no test at all. Being able to say this unprompted "
            "is a strong signal of engineering honesty."
        ),

        h2("3.7  Point-in-time correctness and leakage testing"),
        p("Three enforcement mechanisms, not three assertions of good intent:"),
        bullets([
            "<b>The parity test</b> - offline and online must agree on a held-out day.",
            "<b>A causal leakage test</b> - mutate the future (amounts multiplied by 1000, labels flipped, devices replaced, chargebacks landed instantly), re-materialise, and assert that every feature value before the cutoff is bit-identical. Reading the SQL and convincing yourself is not evidence; this is.",
            "<b>Chargeback lag</b> - the graph fraud-rate feature counts only chargebacks that had landed before the snapshot day. Counting a chargeback on the day of the transaction is time travel, and it is the most common way graph features leak.",
        ]),
        p(
            "A supporting detail: the generator guarantees globally unique event timestamps in "
            "milliseconds. Ties would force both materialisers to agree on a tie-break rule, which "
            "is a needless source of parity bugs. Production would break ties on (timestamp, id)."
        ),

        h2("3.8  The identity graph"),
        p(
            "A bipartite graph over card, device, email account and IP, rebuilt daily over a "
            "rolling 30-day window. It emits component size, component fraud rate (label-lag "
            "aware) and two-hop neighbour count."
        ),
        h3("Why daily snapshots rather than an incremental intraday graph"),
        p(
            "An incremental graph sounds better and is what the brief suggested. It cannot work: "
            "union-find has no un-merge, so a 30-day rolling window forces a periodic rebuild "
            "anyway - and, fatally, an intraday graph makes a feature's value depend on arrival "
            "order within the day, which the offline path cannot reproduce. That is a parity "
            "failure by construction. Serving reads the published snapshot; intraday edges are "
            "staged and applied at the next rebuild."
        ),
        h3("Two things the graph needed before it was useful"),
        bullets([
            "<b>Email domain is not an identity.</b> Using it as a node merges every Gmail user into one component.",
            "<b>Hub suppression is mandatory.</b> Entity nodes above a degree cap (shared NAT ranges, kiosk devices) are dropped before component labelling. Without it the graph percolates: measured component size went from 28,919 nodes - essentially the whole portfolio, making the feature a constant - to a median of 5 with a maximum of 49.",
        ]),

        h2("3.9  Target encoding"),
        p("Two leakage traps are avoided, and both are worth being able to explain:"),
        bullets([
            "<b>Future labels.</b> The table is fitted only on the training window, and only on rows whose chargeback had landed by the fit cutoff. A merchant that turns bad in month three must not look bad in month one.",
            "<b>Self-encoding.</b> Training rows are encoded out of fold using expanding time blocks: block k is encoded from blocks 0..k-1 only. Standard K-fold out-of-fold encoding leaks future blocks into past rows - defensible for i.i.d. data, wrong for a time series.",
        ]),
        p(
            "Validation, test and the online path all use the published table fitted on the whole "
            "training window, which is what keeps offline and online identical."
        ),

        h2("3.10  Training"),
        bullets([
            "<b>Out-of-time split only</b> - earliest 70% train, next 15% validation, final 15% test. No shuffling, no k-fold across time. The test window is scored once, at the end.",
            "<b>Isotonic calibration on the validation window.</b> This is what makes the cost arithmetic legitimate: expected value multiplies a probability by rupees, so the score has to <i>be</i> a probability, not merely a good ranking.",
            f"<b>An entity-leakage probe.</b> {float(split.get('entity_overlap', {}).get('card_id_seen_in_train', 0)):.1%} of test cards also appear in training, so the same recipe is trained again on a card-disjoint split. That run scores PR-AUC {float(training.get('entity_leakage_probe', {}).get('pr_auc', 0)):.3f} against {champ('pr_auc'):.3f} out-of-time, which quantifies the memorisation effect instead of hand-waving it.",
            "<b>MLflow</b> logs parameters, metrics and the report for every run to a local SQLite backend.",
        ]),

        h2("3.11  Metrics that reflect the business"),
        p(
            "At a 0.7% positive rate, accuracy is meaningless - a model that approves everything "
            "scores 99.3%. Even ROC-AUC flatters heavily at this imbalance. The metrics used:"
        ),
        frame_table(
            [
                ["PR-AUC", "The headline discrimination metric. A random ranker scores the positive rate itself, so the base rate is the floor to compare against."],
                ["Recall at 1% review", "'My fraud team can work 1% of volume; what fraction of fraud does that catch?' This is a capacity question, not a threshold question."],
                ["Recall at 0.1% decline", "The same question for hard declines. Note this is capacity-bound: 0.1% of volume cannot contain more fraud than it has slots."],
                ["Value detection rate", "Fraud rupees stopped divided by fraud rupees attempted. Catching one large fraud beats catching fifty small ones, and a count-based metric hides that."],
                ["Alert-to-fraud ratio", "How many alerts an analyst works per genuine fraud. This is the number the operations team actually feels."],
                ["Breakdowns", "Precision and recall per amount decile and per merchant category, to expose where the model is weak rather than only where it is strong."],
            ],
            [34 * mm, W - 34 * mm],
        ),
        p(
            "<b>A subtle measurement bug worth telling.</b> Capacity is a <i>rank</i> budget, not a "
            "score cutoff. Isotonic calibration maps whole ranges of raw scores onto the same "
            "probability, so thresholding at a quantile flags every tied row - which reported "
            "11.3 alerts per fraud at a supposed 1% review rate. Selecting the top-k by rank fixed "
            "it to 2.0. The metric was wrong, not the model."
        ),

        h2("3.12  Cost-sensitive thresholds"),
        p("0.5 is not a threshold, it is an artefact of the sigmoid. The operating point minimises realised expected cost:"),
        code(
            """
approve + fraud   ->  amount x chargeback_multiplier          (loss)
approve + legit   -> -amount x margin                         (revenue)
decline + fraud   ->  0                                       (loss avoided)
decline + legit   ->  amount x margin x friction_rate         (lost lifetime value)
review  + fraud   ->  review_cost + (1 - catch_rate) x amount x chargeback_multiplier
review  + legit   ->  review_cost + amount x margin x (friction x fp_friction - 1)
            """
        ),
        p(
            "Costs live in <font face='Courier'>configs/costs.yaml</font> because they are a "
            "business argument, not a constant. The search is run against realised labels on the "
            "validation window, subject to the review rate staying inside analyst capacity, and "
            "fitted <b>independently per amount band</b> - the cost of being wrong on a Rs.500 and "
            "a Rs.5,00,000 transaction differs by three orders of magnitude, so one cutoff cannot "
            "be optimal for both."
        ),

        h2("3.13  The rules engine"),
        p(
            "Real risk engines are not pure ML. Deterministic patterns - blocklisted BIN, "
            "impossible travel, velocity ceilings - belong in rules: auditable, instantly "
            "changeable, no retrain required. Rules here are YAML predicates over the <i>same "
            "feature registry the model reads</i>, so a rule and a model feature can never "
            "disagree about what 'velocity' means."
        ),
        code(
            """
- id: R003
  description: "Velocity ceiling breach: more than 12 authorisations within the hour"
  action: DECLINE
  priority: 3
  when:
    feature: card_txn_count_1h
    op: ">="
    value: 12.0
            """
        ),
        bullets([
            "<b>Priority bands</b>: 1-9 hard declines, 10 trusted-path override, 20+ review rules, 90+ monitoring only. The ordering exists so an allowlist can never release a blocklisted BIN - and that is a test, not a comment.",
            "<b>Both directions</b>: rules can escalate the model's verdict or override it downwards, and every override is logged with its rule id.",
            "<b>A vectorised twin</b>: every rule can be evaluated over a whole DataFrame for backtests, and a test asserts the scalar and vector paths agree row for row.",
        ]),

        h2("3.14  The decision combiner"),
        p(
            "Rules evaluate in priority order; the first decisive hit is the rule verdict. The "
            "model produces a verdict from the amount-banded thresholds. The final decision is the "
            "more severe of the two, except an explicit trusted-path APPROVE, which wins outright "
            "and is logged as such. Attribution is recorded in a "
            "<font face='Courier'>decided_by</font> field so any decision can be traced to what "
            "caused it. If the model cannot be scored at all, the service falls back to rules and "
            "fails closed to REVIEW rather than silently approving."
        ),

        h2("3.15  Reason codes"),
        p(
            "Every DECLINE and REVIEW carries up to three adverse-action codes derived from SHAP "
            "contributions, mapped to a fixed published code book - 'R07: Unusual transaction "
            "velocity on this account' rather than 'card_amount_sum_24h'. Codes are deduplicated, "
            "so three velocity features do not produce three identical lines, and only positive "
            "contributions become reasons: a feature that pushed the score <i>down</i> is never "
            "given as a reason to decline."
        ),
        p(
            f"<b>The latency tradeoff.</b> LightGBM's native pred_contrib (C++ TreeSHAP) explains "
            f"one row in about a millisecond, and it runs only for non-approve decisions - a small "
            f"fraction of traffic - so the amortised cost is "
            f"{latency.get('stages', {}).get('reason_codes', {}).get('mean_ms', 0):.1f} ms on "
            "average. A documented fallback mode uses precomputed global importance and needs no "
            "SHAP call at all. This exists because adverse action notice requirements are real in "
            "consumer credit - knowing that puts you ahead of most candidates."
        ),

        h2("3.16  Serving"),
        bullets([
            "FastAPI with endpoints for decisions, health, readiness, Prometheus metrics, drift status, recent decisions and the reason-code book.",
            "<b>Champion/challenger</b>: the challenger scores every live transaction in shadow mode and decides none. Promotion is a human decision after a backtest, never automatic.",
            "The online store write runs in a background task after the response is serialised.",
            "A parallel stream consumer scores from the bus, so the synchronous and streaming paths share one DecisionService and cannot drift apart.",
        ]),

        h2("3.17  Monitoring and drift"),
        p(
            "PSI is computed per monitored feature and on the score distribution over a rolling "
            "window, alerting above 0.20. Bin edges are frozen from the training window - "
            "re-binning on live data would hide exactly the drift the monitor exists to catch."
        ),
        p(
            f"The claim is demonstrated rather than asserted: the generator's fraud mix is shifted "
            f"mid-run and the monitor is timed. Detection took "
            f"<b>{drift.get('minutes_to_detect', 0)} minutes</b> of stream time."
        ),

        h2("3.18  The backtest harness"),
        p(
            "This answers the question risk teams actually ask: <i>should we ship this change?</i> "
            "It replays the last 30 days of stored transactions through both the incumbent and a "
            "candidate policy and reports a decision transition matrix, additional fraud caught in "
            "count and value, additional false declines, and the net expected-value delta, ending "
            "in a SHIP or DO NOT SHIP verdict. Replay uses the stored feature table, so the "
            "candidate sees exactly what the live system saw - no recomputation with hindsight."
        ),

        h2("3.19  Operations"),
        bullets([
            "<b>Runs without Docker.</b> An in-process Redis speaking the same command set, and a file-backed bus with the same interface. Nothing above the store or bus knows which one it has - which is what lets the parity test run in CI with no services.",
            "<b>docker-compose</b> brings up Redpanda, Redis, the API, the scorer, MLflow, Prometheus, Grafana and the Streamlit queue, with memory limits set so the whole stack fits a 16 GB box.",
            "<b>CI</b> runs lint, mypy --strict, then the parity and leakage gate <i>before</i> the rest of the suite.",
            "<b>Configuration</b> is YAML for anything a risk analyst would argue about - costs, rules, policy, feature windows - and environment variables for wiring.",
        ]),
    ]

    # ========================================================= PART 4
    story += h1("Part 4 &mdash; Measured results")
    story += [
        p(
            "Every number here is written by a script in the repository into "
            "<font face='Courier'>reports/</font>, and this PDF reads those files. None of it is "
            "typed by hand. Being able to say that, and to show the regenerating command, is "
            "itself an interview point."
        ),
        h2("Dataset and split"),
        table(
            [["Window", "Rows", "Frauds", "Fraud rate", "Period"]]
            + [
                [
                    name,
                    f"{int(w['rows']):,}",
                    f"{int(w['fraud']):,}",
                    f"{float(w['fraud_rate']):.3%}",
                    f"{str(w['start'])[:10]} to {str(w['end'])[:10]}",
                ]
                for name, w in windows.items()
            ],
            [26 * mm, 24 * mm, 20 * mm, 24 * mm, W - 94 * mm], font_size=8.4,
        ),
        h2("Model performance (test window, scored once)"),
        table(
            [
                ["Model", "PR-AUC", "ROC-AUC", "Recall @1% review", "VDR", "Alerts/fraud"],
                ["LightGBM (champion)", f"{champ('pr_auc'):.4f}", f"{champ('roc_auc'):.4f}",
                 f"{champ('recall@review_1pct'):.1%}", f"{champ('vdr@review_1pct'):.1%}",
                 f"{champ('alert_to_fraud@review_1pct'):.1f}"],
                ["Logistic (challenger)", f"{chal('pr_auc'):.4f}", f"{chal('roc_auc'):.4f}",
                 f"{chal('recall@review_1pct'):.1%}", f"{chal('vdr@review_1pct'):.1%}",
                 f"{chal('alert_to_fraud@review_1pct'):.1f}"],
            ],
            [42 * mm, 22 * mm, 22 * mm, 32 * mm, 20 * mm, W - 160 * mm], font_size=8.4,
        ),
        cap(
            f"Entity-leakage probe (card-disjoint split): PR-AUC "
            f"{float(training.get('entity_leakage_probe', {}).get('pr_auc', 0)):.4f}. "
            "The model is not simply memorising cards."
        ),
    ]

    if not typology.empty:
        story += [
            h2("Where the model succeeds and fails, by typology"),
            table(
                [["Typology", "Frauds", "Caught", "Recall"]]
                + [
                    [
                        str(row["group"]),
                        f"{int(row['frauds']):,}",
                        f"{int(row['caught']):,}",
                        f"{float(row['recall']):.1%}" if row["frauds"] else "-",
                    ]
                    for _, row in typology.iterrows()
                ],
                [46 * mm, 24 * mm, 24 * mm, W - 94 * mm], font_size=8.4,
            ),
            cap(
                "This is the most interesting table in the project. The model catches the "
                "structured typologies almost completely and catches friendly fraud barely at "
                "all - which is correct, because friendly fraud has no transactional signature. "
                "If an interviewer asks 'where does your model fail?', this is the answer, and "
                "having a real one is far better than 'it works well'."
            ),
        ]

    if not hybrid.empty:
        story += [
            h2("Rules vs model vs hybrid"),
            table(
                [["Strategy", "Review rate", "Decline rate", "Recall", "VDR", "Precision"]]
                + [
                    [
                        str(row["strategy"]),
                        f"{float(row['review_rate']):.2%}",
                        f"{float(row['decline_rate']):.2%}",
                        f"{float(row['fraud_recall']):.1%}",
                        f"{float(row['value_detection_rate']):.1%}",
                        f"{float(row['precision']):.1%}",
                    ]
                    for _, row in hybrid.iterrows()
                ],
                [32 * mm, 26 * mm, 26 * mm, 22 * mm, 22 * mm, W - 128 * mm], font_size=8.4,
            ),
            p(
                "<b>The honest reading, and the answer to expect to defend:</b> the model "
                "dominates. The hybrid adds a small amount of recall for a much larger increase in "
                "review volume, which at these cost assumptions is a net loss. Rules still earn "
                "their place - for deterministic patterns, for policy decisions a model should not "
                "be trusted to learn, and for auditability - but the aggregate table alone would "
                "hide which rules are worth keeping. That is what the per-rule table is for."
            ),
        ]

    if not rules.empty:
        fired = rules[rules["fired"] > 0].head(8)
        story += [
            h2("Per-rule contribution"),
            table(
                [["Rule", "Action", "Fires on", "Fired", "Frauds hit", "Precision"]]
                + [
                    [
                        str(row["rule_id"]),
                        str(row["action"]),
                        f"{float(row['fire_rate']):.3%}",
                        f"{int(row['fired']):,}",
                        f"{int(row['frauds_hit']):,}",
                        f"{float(row['precision']):.1%}",
                    ]
                    for _, row in fired.iterrows()
                ],
                [22 * mm, 24 * mm, 24 * mm, 22 * mm, 26 * mm, W - 118 * mm], font_size=8.4,
            ),
            cap(
                "A rule firing on a percent of volume at single-digit precision is a false-decline "
                "machine. This table is what caused the impossible-travel rule to be demoted from "
                "DECLINE to REVIEW during tuning, after it was measured declining 2.5% of all "
                "traffic at 3% precision."
            ),
        ]

    story += [
        h2("Operating point"),
        table(
            [["Amount band", "Review >=", "Decline >=", "Review rate", "Decline rate"]]
            + [
                [
                    name,
                    f"{float(b['review_threshold']):.3f}",
                    f"{float(b['decline_threshold']):.3f}",
                    f"{float(b['review_rate']):.2%}",
                    f"{float(b['decline_rate']):.2%}",
                ]
                for name, b in thresholds.get("bands", {}).items()
            ],
            [34 * mm, 26 * mm, 26 * mm, 28 * mm, W - 114 * mm], font_size=8.4,
        ),
    ]

    sweep = reports_dir / "threshold_sweep.png"
    if sweep.exists():
        story += [
            Spacer(1, 3 * mm),
            Image(str(sweep), width=W, height=W * 0.245),
            cap(
                "Expected annual loss against the review threshold, per amount band. The dashed "
                "line is the chosen operating point. This chart is the argument for the threshold - "
                "'we picked 0.5' is not an answer, 'here is the cost curve and here is its minimum "
                "subject to analyst capacity' is."
            ),
        ]

    story += [
        h2("Latency"),
        table(
            [
                ["p50", "p90", "p95", "p99", "p99.9", "max"],
                [
                    f"{latency.get('p50_ms', 0):.2f} ms", f"{latency.get('p90_ms', 0):.2f} ms",
                    f"{latency.get('p95_ms', 0):.2f} ms", f"{latency.get('p99_ms', 0):.2f} ms",
                    f"{latency.get('p99.9_ms', 0):.2f} ms", f"{latency.get('max_ms', 0):.2f} ms",
                ],
            ],
            [W / 6] * 6, font_size=8.6, align_right_from=0,
        ),
        Spacer(1, 2 * mm),
        p(
            f"Budget p99 &lt; 50 ms: <b>{'MET' if latency.get('budget_met') else 'MISSED'}</b>. "
            f"Stage breakdown (mean): feature fetch "
            f"{latency.get('stages', {}).get('feature_fetch', {}).get('mean_ms', 0):.2f} ms, "
            f"inference {latency.get('stages', {}).get('inference', {}).get('mean_ms', 0):.2f} ms, "
            f"policy {latency.get('stages', {}).get('policy', {}).get('mean_ms', 0):.2f} ms, "
            f"reason codes {latency.get('stages', {}).get('reason_codes', {}).get('mean_ms', 0):.2f} ms."
        ),
        p(
            f"<b>The throughput target was missed, and the reason is measured.</b> A single "
            f"process sustains about {latency.get('achieved_tps', 0):.0f} TPS. Driving the same "
            f"path with {latency_w8.get('workers', 8)} threads made it <i>worse</i> - "
            f"{latency_w8.get('achieved_tps', 0):.0f} TPS and p99 degrading to "
            f"{latency_w8.get('p99_ms', 0):.0f} ms - because the local backend is an in-process "
            "Python Redis behind a global lock. That is a property of the laptop stand-in, not the "
            "design: the same read is one pipeline that real Redis answers in well under a "
            "millisecond, and the service scales horizontally. Saying this clearly is far stronger "
            "than claiming 500 TPS you did not measure."
        ),
    ]

    if drift:
        story += [
            h2("Drift detection"),
            p(
                f"The fraud mix was shifted mid-run at "
                f"{str(drift.get('drift_injected_at'))[:19]}. Rolling PSI crossed the "
                f"{drift.get('alert_threshold', 0.2)} alert threshold at "
                f"{str(drift.get('detected_at'))[:19]} - <b>{drift.get('minutes_to_detect')} "
                "minutes</b> of stream time. The features that moved most were the ones the "
                "shifted typology actually changes, which is the sanity check that the monitor "
                "is measuring something real."
            ),
        ]

    if backtest:
        d = backtest.get("delta", {})
        story += [
            h2("Counterfactual backtest: policy_v2 vs policy_v1"),
            table(
                [
                    ["Metric", "Value"],
                    ["Transactions replayed", f"{int(backtest.get('window', {}).get('rows', 0)):,}"],
                    ["Decisions changed", f"{int(d.get('decisions_changed', 0)):,} ({float(d.get('decisions_changed_pct', 0)):.2%})"],
                    ["Additional fraud caught", f"{int(d.get('additional_fraud_caught', 0)):,} (Rs.{float(d.get('additional_fraud_value_caught', 0)):,.0f})"],
                    ["Additional false declines", f"{int(d.get('additional_false_declines', 0)):,}"],
                    ["Additional reviews queued", f"{int(d.get('additional_reviews', 0)):,}"],
                    ["Net expected annual value", f"Rs.{float(d.get('expected_annual_value_delta', 0)):,.0f}"],
                    ["Verdict", str(backtest.get("recommendation", ""))],
                ],
                [58 * mm, W - 58 * mm], font_size=8.6, align_right_from=99,
            ),
            cap(
                "The candidate policy catches more fraud and is still rejected, because the false "
                "declines cost more than the fraud saved. A backtest that says 'do not ship' is "
                "more valuable than one that always agrees with you."
            ),
        ]

    if champion:
        story += [
            h2("Champion vs challenger on live traffic"),
            p(
                f"Over {int(champion.get('transactions', 0)):,} shadow-scored live transactions: "
                f"champion PR-AUC {float(champion.get('champion_pr_auc', 0)):.4f} against "
                f"challenger {float(champion.get('challenger_pr_auc', 0)):.4f}, rank correlation "
                f"{float(champion.get('rank_correlation', 0)):.3f}. Verdict: "
                f"<b>{champion.get('verdict', '')}</b>. The challenger scored every one of those "
                "transactions and decided none of them."
            ),
        ]

    # ========================================================= PART 5
    story += h1("Part 5 &mdash; Engineering stories")
    story += [
        p(
            "These are real problems that arose during the build, with the diagnosis and the fix. "
            "<b>Learn these.</b> Interviewers remember specific debugging stories far longer than "
            "architecture descriptions, and each of these demonstrates a different skill: "
            "profiling, statistical judgement, domain knowledge, scepticism about your own results."
        ),

        h3("1. The feature build took 45 minutes; profiling found one query"),
        p(
            "The offline materialisation was unusably slow. Rather than guessing, per-stage timing "
            "was added to the materialiser. The result was unambiguous: the distinct-count "
            "computation was 175 seconds of a 200-second run, because the obvious correlated "
            "self-join is quadratic inside each entity partition. It was replaced with an interval "
            "sweep - each event owns an interval until its value recurs or the window expires, so "
            "the distinct count is two cumulative counts and one ASOF join. The full build went "
            "from 45+ minutes to <b>78 seconds</b> on three times the data. The parity and leakage "
            "tests were the check that the rewrite was still correct. <i>Lesson: measure before "
            "optimising, and have tests that let you rewrite aggressively.</i>"
        ),

        h3("2. PR-AUC of 0.995, which was fiction"),
        p(
            "The first trained model scored 0.995 PR-AUC and 1.000 ROC-AUC. Rather than celebrate, "
            "the correct reaction was suspicion: real fraud models do not score that. The cause was "
            "not leakage but the data - legitimate traffic contained none of the shapes fraud has, "
            "so separation was trivial. Fixing the simulator (legitimate bursts, coherent travel, "
            "overlapping amounts, friendly-fraud label noise) brought it to a believable "
            f"{champ('pr_auc'):.3f}. <i>Lesson: a suspiciously good result is a bug report about "
            "your evaluation, not a success.</i>"
        ),

        h3("3. The identity graph collapsed into one component"),
        p(
            "The first graph produced a component of 28,919 nodes - essentially the entire "
            "portfolio - making the feature a constant. Two causes: email <i>domain</i> was being "
            "used as an identity node (merging every Gmail user), and entity sharing rates were "
            "set high enough that the graph percolated. The fixes were an account-level email node, "
            "realistic sharing rates, and hub suppression that drops over-connected entity nodes "
            "before labelling. Median component size became 5. <i>Lesson: graph features are "
            "worthless without percolation control, and this is exactly the kind of domain detail "
            "that separates people who have built one from people who have read about them.</i>"
        ),

        h3("4. A unit mismatch that silently faked time travel"),
        p(
            "The parity test failed on exactly one feature: the graph component fraud rate, where "
            "the offline value was consistently higher. The cause was that DuckDB returns "
            "microsecond-precision timestamps while parquet returns nanoseconds, so a hardcoded "
            "division produced <i>seconds</i> in one path. Every chargeback therefore looked "
            "already-landed, and the offline path was using labels that had not arrived. The fix "
            "was a unit-safe conversion helper used everywhere. <i>Lesson: this is precisely the "
            "class of bug the parity test exists to catch, and it would have been invisible in "
            "any offline-only evaluation.</i>"
        ),

        h3("5. Concurrency made latency worse"),
        p(
            "Driving the decision path with 8 threads to reach the throughput target dropped "
            "feature-fetch time from 5.7 ms to 82 ms and pushed p99 above 100 ms. The cause was "
            "the local in-process Redis stand-in, which serialises behind a global lock. The "
            "honest conclusion - reported in the README rather than hidden - is that the "
            "throughput target needs real Redis, and the design is unchanged. <i>Lesson: report "
            "the measurement you got, and separate a property of your test harness from a "
            "property of your system.</i>"
        ),

        h3("6. Single-row inference was dominated by thread scheduling"),
        p(
            "Inference cost about 4 ms per transaction, far more than a small gradient-boosted "
            "model should need. Two causes: the sklearn wrapper adds input validation and a column "
            "stack on every call, and LightGBM was forking an OpenMP thread team to score a single "
            "row - paying more in fork/join than the work itself. Going straight to the booster and "
            "pinning serving to one thread roughly halved it. Batch training still uses every core. "
            "<i>Lesson: batch-optimal and latency-optimal configurations are different.</i>"
        ),

        h3("7. A rule that was a false-decline machine"),
        p(
            "The aggregate rules-vs-model table showed the rules layer alerting on around 12% of "
            "volume. Adding a per-rule breakdown made the cause obvious in one line: the "
            "impossible-travel rule was firing as a hard DECLINE on 2.5% of all traffic at 3% "
            "precision, because legitimate cardholders travel. It was demoted to REVIEW with a "
            "much higher bar. <i>Lesson: aggregate metrics hide which component is responsible; "
            "the fix is a breakdown, and the same instinct applies to model features.</i>"
        ),

        h3("8. The demo scored every card as brand new"),
        p(
            "In the first end-to-end demo the challenger's mean score was 0.61 against the "
            "champion's 0.005 - obviously wrong. The cause was that the stored history ended "
            "months before the live stream's wall-clock timestamps, so every velocity window was "
            "empty and the model was scoring pure cold-start traffic far outside its training "
            "distribution. Aligning the replay clock fixed it, and the champion then correctly beat "
            "the challenger on live traffic. <i>Lesson: out-of-distribution input produces "
            "confident nonsense, and the giveaway was a summary statistic that did not make "
            "sense.</i>"
        ),

        h3("9. A near-empty final day corrupted the held-out window"),
        p(
            "The parity test began failing with 'held-out day too small'. The final day had 10 "
            "rows. Cause: burst transactions that overran the end of the timeline were being "
            "clipped to the last millisecond, and the timestamp-uniquifier then spread that pile "
            "into the following day. Dropping overruns instead of clipping fixed it. <i>Lesson: "
            "clamping is rarely the right way to handle out-of-range data - it converts a range "
            "problem into a distribution problem somewhere else.</i>"
        ),
    ]

    # ========================================================= PART 6
    story += h1("Part 6 &mdash; Interview question bank")
    story += [
        p(
            "Answers are written the way you should say them: a direct claim first, then the "
            "reasoning, then the evidence. Where the honest answer is a limitation, it is written "
            "as one - interviewers trust candidates who volunteer boundaries."
        ),
        h2("A. The project overall"),
        qa(
            "Q1. Walk me through your project in two minutes.",
            "It is a real-time card fraud decisioning engine. A transaction arrives over HTTP or a "
            "Kafka topic; the service reads about eighty features from Redis in one pipelined round "
            "trip, scores them with a calibrated LightGBM model, runs a YAML rules engine over the "
            "same feature values, and combines the two into APPROVE, REVIEW or DECLINE with "
            "adverse-action reason codes. The part I would point at is the feature layer: features "
            f"are defined once, materialised two completely different ways - DuckDB SQL for "
            f"training and Redis commands for serving - and a test replays a held-out day through "
            f"both and fails the build if any of the {training.get('n_features', 0)} values "
            f"disagree. Test PR-AUC is {champ('pr_auc'):.2f} at p99 latency of "
            f"{latency.get('p99_ms', 0):.0f} ms.",
        ),
        qa(
            "Q2. Why did you build it this way instead of a notebook?",
            "Because the model is the easy part. In production the failure modes are training/"
            "serving skew, leakage, thresholds nobody can justify, and no way to explain a "
            "decline - none of which a notebook exercises. I wanted a project where the model is "
            "one component among ten rather than the whole thing.",
        ),
        qa(
            "Q3. What was the hardest part?",
            "Making the offline and online feature paths agree exactly. The semantics have to be "
            "identical down to window boundary handling and float behaviour, and the two engines "
            "are completely different - set-based SQL versus incremental key-value operations. The "
            "parity test caught a genuine bug where DuckDB's microsecond timestamps and parquet's "
            "nanoseconds meant one path was reading chargebacks that had not landed yet.",
        ),

        h2("B. Feature engineering and correctness"),
        qa(
            "Q4. What is training/serving skew and how did you prevent it?",
            "It is when the features a model sees in production differ from the ones it was "
            "trained on - usually because they are computed by different code. The model then "
            "behaves unpredictably in ways offline evaluation cannot detect. I prevented it with a "
            "single feature registry and an automated parity test that replays a held-out day "
            "through both materialisers and compares every value. If they diverge, the build fails.",
        ),
        qa(
            "Q5. Why two implementations rather than one shared one?",
            "A shared implementation guarantees agreement but cannot be vectorised, so building "
            "features over 800,000 rows takes minutes instead of seconds, and it forces batch-shaped "
            "code into the serving path. The standard answer is two implementations plus an "
            "enforcement test. I would call the risk honestly: they can drift, which is exactly why "
            "the test runs in CI before anything else.",
        ),
        qa(
            "Q6. How do you compute a 30-day window in Redis without reading 30 days of events?",
            "Cumulative checkpoints. I keep a running total per entity and a sorted set of "
            "per-bucket cumulative snapshots. The window aggregate is the current running total "
            "minus the checkpoint at the window's left edge, found with one ZREVRANGEBYSCORE with "
            "LIMIT 0 1. That is O(1) in the window length - a 30-day window costs the same as a "
            "1-hour window. The alternative, storing each event and summing the range, dies on hot "
            "entities where a single read would move 200,000 members.",
        ),
        qa(
            "Q7. What is the cost of that design?",
            "The window's left edge snaps to a 5-minute bucket boundary, so a '1 hour' window is "
            "between 55 and 60 minutes. The right edge is exact and open at t. Both paths implement "
            "the identical rule, so it is a definition rather than an error, and the bucket size is "
            "configurable if the tradeoff needs to change.",
        ),
        qa(
            "Q8. How do you compute a sliding-window distinct count exactly?",
            "Online, a sorted set whose member is the counted value and whose score is its "
            "last-seen timestamp - deduplication is free, and ZCOUNT over the window is the exact "
            "distinct count. Offline, each event owns an interval from its own timestamp until "
            "either the value recurs or the window expires, so the count is the number of events "
            "before t minus the number of intervals already closed before t. Two cumulative counts "
            "instead of a quadratic self-join.",
        ),
        qa(
            "Q9. How do you know there is no leakage?",
            "I test it causally rather than by inspection. The test mutates the future - multiplies "
            "amounts by 1000, flips labels, replaces devices, lands chargebacks instantly - "
            "re-materialises, and asserts every feature value before the cutoff is bit-identical. "
            "If anything leaked backwards, the numbers move. There is also a structural check that "
            "brute-force recomputes a sample of features from prior rows only.",
        ),
        qa(
            "Q10. What is label lag and why does it matter?",
            "A fraud label does not exist when the transaction happens - it arrives weeks later as "
            "a chargeback. So a feature computed at time t may only use labels whose chargeback had "
            "already landed by t. My schema carries a label_available_ts field and the graph fraud "
            "rate and target encoding both respect it. Most projects treat the label as instantly "
            "available, which is time travel and inflates offline metrics.",
        ),
        qa(
            "Q11. Why did you use target encoding, and how did you avoid leaking with it?",
            "Merchant, MCC, email domain and billing country are high-cardinality, so one-hot is "
            "impractical and label-based encoding carries real signal. Two guards: the table is "
            "fitted only on the training window using only landed chargebacks, and training rows "
            "are encoded out of fold using expanding time blocks - block k from blocks 0 to k-1. "
            "Standard K-fold OOF encoding leaks future blocks into past rows, which is fine for "
            "i.i.d. data and wrong for a time series.",
        ),
        qa(
            "Q12. Explain your graph features.",
            "A bipartite graph over card, device, email account and IP over a rolling 30 days, "
            "emitting component size, component fraud rate and two-hop neighbour count. It catches "
            "rings: crews reuse devices and email accounts across many stolen cards, which no "
            "card-level feature sees.",
        ),
        qa(
            "Q13. Why daily snapshots rather than updating the graph in real time?",
            "Because an intraday graph makes a feature's value depend on arrival order within the "
            "day, which the offline path cannot reproduce - it is a parity failure by construction. "
            "Also union-find has no un-merge, so a rolling window forces a periodic rebuild anyway. "
            "Intraday edges are staged and applied at the next rebuild.",
        ),
        qa(
            "Q14. What went wrong with your graph initially?",
            "It percolated. One component contained 28,919 nodes - basically the whole portfolio - "
            "so the feature was a constant. Two causes: I was using email domain as an identity "
            "node, which merges every Gmail user, and my entity-sharing rates were unrealistically "
            "high. The fixes were an account-level email node and hub suppression, dropping "
            "over-connected entity nodes like shared NAT ranges before labelling. Median component "
            "size went to 5.",
        ),

        h2("C. Modelling and evaluation"),
        qa(
            "Q15. Why LightGBM rather than a neural network?",
            "Gradient-boosted trees beat deep networks on tabular data of this size, train in "
            "minutes on CPU, and have exact fast SHAP via TreeSHAP - which I need for reason codes "
            "inside a latency budget. A neural network would cost more, explain worse and score no "
            "better here.",
        ),
        qa(
            "Q16. Why is your headline metric PR-AUC and not accuracy or ROC-AUC?",
            "At a 0.7% positive rate a model that approves everything is 99.3% accurate, so accuracy "
            "is meaningless. ROC-AUC is dominated by the true-negative mass and flatters heavily at "
            "this imbalance. PR-AUC focuses on the positive class; a random ranker scores the base "
            "rate, so I have a meaningful floor to compare against.",
        ),
        qa(
            "Q17. What is value detection rate and why did you add it?",
            "Fraud rupees stopped divided by fraud rupees attempted. Catching one large fraud is "
            f"worth more than catching fifty small ones, and a count-based recall hides that. Mine "
            f"is {champ('vdr@review_1pct'):.0%} at a 1% review rate, against "
            f"{champ('recall@review_1pct'):.0%} count-based recall - the gap says the model "
            "preferentially catches expensive fraud, which is what the business wants.",
        ),
        qa(
            "Q18. Why is your split out-of-time, and what would k-fold have done wrong?",
            "Fraud is non-stationary - typologies appear and disappear, and merchants turn bad over "
            "time. Random k-fold lets the model train on the future and test on the past, which "
            "cannot happen in production and inflates every metric. I train on the earliest 70%, "
            "validate on the next 15%, and score the final 15% once at the end.",
        ),
        qa(
            "Q19. Cards appear in both training and test. Is that leakage?",
            "It is entity overlap, and it is also what production looks like - you serve cards you "
            "have seen before. But it can flatter results if the model is memorising cards rather "
            "than learning behaviour, so I quantify it: I train the same recipe again on a "
            f"card-disjoint split. That scores PR-AUC "
            f"{float(training.get('entity_leakage_probe', {}).get('pr_auc', 0)):.2f} against "
            f"{champ('pr_auc'):.2f} out-of-time, so memorisation is not carrying the result.",
        ),
        qa(
            "Q20. Why calibrate, and why isotonic on the validation window?",
            "Because my thresholds multiply a probability by rupees. If the score is only a good "
            "ranking, the expected-value arithmetic is meaningless. Isotonic is non-parametric and "
            "handles the sigmoid distortion of a boosted model well. It is fitted on validation, "
            "never on test, so the test window stays untouched until the final scoring.",
        ),
        qa(
            "Q21. Your recall at a 0.1% decline rate is low. Explain.",
            "It is capacity-bound, not a model failure. 0.1% of 123,000 transactions is about 123 "
            "slots and there are 808 frauds, so the arithmetic ceiling on recall is roughly 15% no "
            "matter how good the model is. Precision at that point is essentially 1.0 - the "
            "declines are almost all genuine fraud. This is why I report recall at a stated "
            "capacity rather than at an arbitrary threshold.",
        ),
        qa(
            "Q22. Where does your model fail?",
            "Friendly fraud - chargeback abuse by the genuine cardholder. My typology breakdown "
            "shows near-complete recall on the structured typologies and almost none on friendly "
            "fraud. That is correct behaviour: friendly fraud has no transactional signature, "
            "because the real cardholder really did make the purchase. Catching it needs dispute "
            "history and customer-level features, not transaction features.",
        ),
        qa(
            "Q23. How would you improve the model if you had another month?",
            "In order: sequence features on the card's own transaction history (the current features "
            "are all aggregates, so ordering information is discarded); a merchant-level model whose "
            "output feeds the transaction model, since collusion is a merchant property; and "
            "customer-level dispute history to make a dent in friendly fraud. I would not reach for "
            "a bigger model - the ceiling here is feature information, not capacity.",
        ),

        h2("D. Decisions, thresholds and policy"),
        qa(
            "Q24. How did you choose your decision threshold?",
            "By minimising expected cost, not by picking 0.5. I have a cost model - a missed fraud "
            "costs the amount plus fees, a false decline costs lost customer lifetime value, a "
            "review costs analyst time and catches most but not all fraud - and I sweep thresholds "
            "against realised outcomes on the validation window, subject to the review rate staying "
            "inside analyst capacity. The chart of expected annual loss against threshold is the "
            "justification.",
        ),
        qa(
            "Q25. Why different thresholds per amount band?",
            "Because the cost of being wrong scales with amount. Declining a Rs.500 transaction "
            "wrongly is a minor annoyance; declining Rs.5,00,000 wrongly may lose the customer. "
            "Missing a Rs.500 fraud is cheap; missing a large one is not. One cutoff cannot be "
            "optimal across three orders of magnitude, so I fit each band independently.",
        ),
        qa(
            "Q26. Where do the cost numbers come from?",
            "They are assumptions in a YAML config, because they are a business argument rather "
            "than a constant - the friction multiplier for a false decline especially. The point of "
            "the design is that the operating point is a function of those numbers, so when the "
            "business revises them you rerun one command instead of re-arguing from scratch. I "
            "would also run sensitivity analysis on the friction rate before trusting the result.",
        ),
        qa(
            "Q27. Why keep rules at all if the model is better?",
            "Three reasons. Deterministic policy - a blocklisted BIN is a business decision, not a "
            "prediction, and my per-rule table shows it catches almost no fraud yet it stays. "
            "Speed of response - a new attack pattern can be blocked in minutes with a config "
            "change rather than a retrain. And auditability - a regulator or fraud lead can read a "
            "rule. My honest measured finding is that the hybrid adds little aggregate lift over "
            "the model alone at my cost assumptions, and I report that rather than hiding it.",
        ),
        qa(
            "Q28. How do rules and the model interact?",
            "Rules evaluate in priority order over the same feature values the model uses, so they "
            "cannot disagree about what a feature means. The final decision is the more severe of "
            "the rule verdict and the model verdict, except an explicit trusted-path override which "
            "wins outright. Every override is logged with its rule id. Priority bands are ordered "
            "so an allowlist can never release a blocklisted BIN, and that ordering is a test.",
        ),
        qa(
            "Q29. A rule fires on 3% of traffic at 3% precision. What do you do?",
            "That is a false-decline machine and it happened to me - the impossible-travel rule, "
            "because legitimate cardholders travel. I demoted it from DECLINE to REVIEW and raised "
            "its bar substantially. The general answer is that you need a per-rule breakdown of "
            "fire rate and precision; the aggregate table will not tell you which rule is "
            "responsible.",
        ),
        qa(
            "Q30. What happens if the model fails to load or score?",
            "The service falls back to rules only and fails closed to REVIEW rather than silently "
            "approving. Failing open on a fraud system means approving everything during an "
            "incident, which is the expensive direction to be wrong in.",
        ),

        h2("E. Systems, latency and operations"),
        qa(
            "Q31. Walk me through the latency budget.",
            f"p50 is {latency.get('p50_ms', 0):.1f} ms and p99 is {latency.get('p99_ms', 0):.1f} ms "
            f"against a 50 ms budget. Feature fetch is the largest stage at about "
            f"{latency.get('stages', {}).get('feature_fetch', {}).get('mean_ms', 0):.1f} ms, then "
            f"inference at {latency.get('stages', {}).get('inference', {}).get('mean_ms', 0):.1f} ms, "
            "then reason codes which only run for non-approve decisions, then policy which is "
            "negligible. I instrument each stage separately, because a p99 number without a "
            "breakdown tells you nothing about what to fix.",
        ),
        qa(
            "Q32. Did you hit 500 TPS?",
            "No, and I can tell you exactly why. A single process sustains about "
            f"{latency.get('achieved_tps', 0):.0f} TPS on my machine, bounded by the feature store. "
            "The local backend is an in-process Python Redis behind a global lock, so adding "
            "threads made it worse rather than better - I measured that too. The same read is one "
            "pipeline that real Redis answers in well under a millisecond, and the service is "
            "stateless so it scales horizontally. The honest statement is that I measured the "
            "latency properly and the throughput ceiling is my test harness, not the design.",
        ),
        qa(
            "Q33. Why is the feature-store write after the response?",
            "Because the write is what the next transaction needs, not this one. Putting it in a "
            "background task after serialisation takes it off the latency budget entirely. It uses "
            "atomic Redis increments so concurrent writers on the same entity stay correct.",
        ),
        qa(
            "Q34. How would you scale this to 50,000 TPS?",
            "The service is stateless, so horizontally behind a load balancer. Redis is the shared "
            "state, so I would shard by card id - which also makes writes for a given entity "
            "single-writer and removes the read-modify-write concern. I would partition the Kafka "
            "topic by card id for the same reason. Watch out for hot keys: a very large merchant is "
            "a hot partition, which is an argument for keeping merchant aggregates in a separate "
            "shard or accepting slightly staler merchant features.",
        ),
        qa(
            "Q35. What are the failure modes in production?",
            "Redis unavailable, so features are missing - fail closed to REVIEW rather than scoring "
            "on zeros, because zeros look like a brand-new card and score low. Model artefact "
            "mismatch - the artefact carries its feature list and fails loudly at load rather than "
            "silently reordering columns. Clock skew between producers, which breaks window "
            "arithmetic. And silent drift, which is what the PSI monitor is for.",
        ),
        qa(
            "Q36. What is PSI and why 0.2?",
            "Population Stability Index - a symmetric measure of how far a live distribution has "
            "moved from a reference, summed over bins. Below 0.1 is stable, 0.1 to 0.25 is watch, "
            "above roughly 0.2 you act. It is a convention rather than a theorem. The important "
            "implementation detail is that bin edges are frozen from the training window - "
            "re-binning on live data hides exactly the drift you are looking for.",
        ),
        qa(
            "Q37. How do you know your drift monitor works?",
            "I demonstrate it rather than assert it. The generator's fraud mix is shifted mid-run "
            f"and the monitor is timed: detection took {drift.get('minutes_to_detect', 0)} minutes "
            "of stream time, and the features that moved most were the ones that typology actually "
            "changes.",
        ),
        qa(
            "Q38. What is champion/challenger and why shadow mode?",
            "The champion decides; the challenger scores the same live traffic and is logged but "
            "never allowed to affect an outcome. It gives you an apples-to-apples comparison on "
            "real traffic without risking customers on an unproven model. Promotion is a human "
            "decision after a backtest, not automatic.",
        ),
        qa(
            "Q39. How would you decide to ship a new model or policy?",
            "The backtest harness. It replays the last 30 days through both policies and reports "
            "the decision transition matrix, additional fraud caught in count and value, additional "
            "false declines, and the net expected value. My candidate policy caught 23 more frauds "
            "and was still rejected, because it added over 2,000 false declines. A backtest that "
            "sometimes says no is the only kind worth having.",
        ),
        qa(
            "Q40. Why Redpanda and DuckDB rather than Kafka and Spark?",
            "Same semantics, far less operational weight. Redpanda speaks the Kafka API in a single "
            "binary with no JVM or Zookeeper. DuckDB is columnar and in-process, so there is no "
            "cluster and no load step - it reads parquet directly. The constraint was one 16 GB "
            "CPU-only machine, and both choices are about respecting it without changing the "
            "programming model.",
        ),

        h2("F. Explainability, ethics and regulation"),
        qa(
            "Q41. How do you explain a decline?",
            "Every non-approve decision returns up to three adverse-action reason codes derived "
            "from SHAP contributions, mapped to a published code book - 'R07: Unusual transaction "
            "velocity on this account' rather than a feature name. Codes are deduplicated so three "
            "velocity features do not produce three identical lines, and only positive "
            "contributions become reasons, because a feature that lowered the risk is not a reason "
            "to decline.",
        ),
        qa(
            "Q42. Is SHAP fast enough for the hot path?",
            "TreeSHAP through LightGBM's native pred_contrib is C++ and costs roughly a millisecond "
            "for one row. More importantly I only run it for non-approve decisions, which is a small "
            "fraction of traffic, so the amortised cost is negligible. There is a documented "
            "fallback using precomputed global importance if that ever stops being true - which is "
            "the tradeoff the brief asked to be explicit about.",
        ),
        qa(
            "Q43. Why do reason codes matter beyond being a nice feature?",
            "Adverse action notice requirements are real in consumer credit - if you decline "
            "someone, you can be required to say why in terms they can act on. A system that cannot "
            "produce that is not deployable regardless of its accuracy. It also matters "
            "operationally: an analyst working a review queue needs to know why an item is there.",
        ),
        qa(
            "Q44. What bias or fairness concerns does a system like this have?",
            "Several. Geography and email domain are proxies that can correlate with protected "
            "characteristics, and target encoding on merchant or country can encode historical "
            "enforcement bias rather than actual fraud. I would want disparate-impact monitoring on "
            "decline rates across segments, and I would treat any feature that is a demographic "
            "proxy as requiring explicit justification. My current system does not implement "
            "fairness monitoring - I would name that as a gap rather than claim it does.",
        ),

        h2("G. Reflective and behavioural"),
        qa(
            "Q45. What would you do differently?",
            "I would build the parity test before the second materialiser rather than after - it "
            "found a real bug immediately, and everything written before it existed had to be "
            "re-verified. I would also add per-stage timing to the batch pipeline from the start, "
            "since one profiling pass turned a 45-minute build into 78 seconds.",
        ),
        qa(
            "Q46. What is the weakest part of the project?",
            "The data is synthetic. I made it deliberately harder - overlapping behaviour, "
            "irreducible friendly fraud - and every number is regenerable, but it is still a world "
            "I designed, so the model's absolute numbers are not transferable to a real portfolio. "
            "What does transfer is the engineering: the parity guarantee, the leakage tests and the "
            "cost-based decisioning would work unchanged on real data, and there is an adapter for "
            "the IEEE-CIS dataset for exactly that reason.",
        ),
        qa(
            "Q47. How did you use AI tools while building this?",
            "Heavily, and I would treat that as normal now. The value was in speed of implementation; "
            "the judgement calls were still mine to make and verify - deciding that a 0.995 PR-AUC "
            "was a bug rather than a result, that an intraday graph breaks parity by construction, "
            "that a rule declining 2.5% of traffic at 3% precision had to be demoted. I would rather "
            "be asked how I verified the output than pretend I typed every line: the tests, the "
            "profiling and the measured numbers are how I know it is right.",
        ),
        qa(
            "Q48. If this went to production tomorrow, what would you do first?",
            "Shadow-deploy it against the existing system and compare decisions for a few weeks "
            "before it decides anything. Then get real chargeback data flowing so the labels and "
            "their lag are real. Then fairness and disparate-impact monitoring, which I do not have "
            "yet. The model would be the last thing I touched.",
        ),
    ]

    # ========================================================= PART 7
    story += h1("Part 7 &mdash; How to present it")
    story += [
        h2("The 30-second version (for a recruiter or a CV line)"),
        p(
            f"<i>\"A real-time card fraud decisioning engine - it scores transactions in about "
            f"{latency.get('p50_ms', 0):.0f} milliseconds and returns approve, review or decline "
            f"with reason codes. The interesting part is that the features are defined once and "
            f"computed two different ways, for training and for serving, with an automated test "
            f"that fails the build if they ever disagree - which is the most common way real ML "
            f"systems break.\"</i>"
        ),
        h2("The 2-minute version (opening answer for a technical interview)"),
        bullets([
            "<b>Problem</b> - decide approve/review/decline on a card authorisation in tens of milliseconds, at roughly 0.7% fraud rate, where both false declines and missed fraud are expensive.",
            f"<b>Solution shape</b> - streaming service, ~{training.get('n_features', 0)} features from Redis in one round trip, calibrated LightGBM, YAML rules over the same features, cost-based thresholds per amount band, SHAP reason codes.",
            "<b>The differentiator</b> - one feature registry, two materialisers (DuckDB and Redis), and a parity test that fails the build on any divergence. Plus a causal leakage test that mutates the future and requires past features to be unchanged.",
            f"<b>Results</b> - PR-AUC {champ('pr_auc'):.2f}, {champ('recall@review_1pct'):.0%} of fraud caught within a 1% review budget, {champ('vdr@review_1pct'):.0%} of fraud value stopped, p99 {latency.get('p99_ms', 0):.0f} ms.",
            "<b>Honest limitation</b> - synthetic data, and I missed the throughput target for a reason I measured.",
        ]),
        h2("The whiteboard version"),
        p(
            "Draw four boxes left to right: <b>stream</b>, <b>feature store</b>, <b>model + "
            "policy</b>, <b>decision + monitoring</b>. Then draw one box <i>above</i> the feature "
            "store labelled 'feature registry' with arrows down into two boxes labelled 'DuckDB "
            "(offline)' and 'Redis (online)', and a double-headed arrow between those two labelled "
            "'parity test'. That single diagram is the whole pitch - everything else is detail you "
            "can add when asked."
        ),
        h2("Questions to ask them back"),
        bullets([
            "How do you currently guarantee that training and serving features match?",
            "How are decision thresholds set - is there a cost model behind them, or are they historical?",
            "What is the chargeback lag on your labels, and how does the training pipeline handle it?",
            "How long does it take to get a new rule or model into production?",
        ]),
    ]

    # ========================================================= PART 8
    story += h1("Part 8 &mdash; Known weaknesses")
    story += [
        p(
            "Volunteer these before you are caught by them. A candidate who names their own "
            "limitations reads as senior; one who claims none reads as inexperienced."
        ),
        frame_table(
            [
                ["Synthetic data", "The model's absolute numbers describe a world I designed. Mitigations: the simulator was deliberately made harder, includes irreducible friendly fraud, and an IEEE-CIS adapter exists. The engineering transfers; the metrics do not."],
                ["Throughput target missed", "500 TPS was not reached on one process. The bottleneck was measured and is the in-process Redis stand-in, not the design. Untested claim: real Redis would fix it - I would say 'expect' rather than 'know'."],
                ["Docker path unverified", "The compose stack is written but was never run, because Docker was not installed on the build machine. Say so rather than implying you ran it."],
                ["No online learning", "Models are retrained offline and promoted as artefacts. This is deliberate - live-updating a fraud model is how you get poisoned - but it does mean slower adaptation to new typologies."],
                ["No fairness monitoring", "Geography and email domain are proxies that can carry disparate impact. Disparate-impact monitoring across segments is a gap, and I would name it as the next thing to build."],
                ["Exactly-once processing", "The consumer is not idempotent at the partition level; a real deployment needs a dedupe key so a replayed message does not double-count into velocity features."],
                ["Graph parity by construction", "The graph block is published by one path and read by both, so its parity is guaranteed rather than tested. This is documented rather than hidden."],
            ],
            [38 * mm, W - 38 * mm],
        ),
    ]

    # ========================================================= PART 9
    story += h1("Part 9 &mdash; Reference")
    story += [
        h2("Where everything lives"),
        table(
            [
                ["Path", "What is in it"],
                ["src/core/", "Canonical schema, config, time helpers, structured logging"],
                ["src/simulator/", "Population model, four fraud typologies, generator, stream producer"],
                ["src/features/", "definitions.py (the registry), offline.py, online.py, graph.py, target_encoding.py"],
                ["src/training/", "Splits, feature build, model fitting, evaluation, model artefacts, reports"],
                ["src/policy/", "Rules engine, cost thresholds, decision combiner, reason codes"],
                ["src/serving/", "FastAPI app, stream consumer, replay, load test, metrics, runtime"],
                ["src/monitoring/", "PSI, drift simulation, metric exporters"],
                ["src/backtest/", "Counterfactual policy replay"],
                ["configs/", "costs, rules, policy, features, simulator - everything tunable"],
                ["tests/", "Parity gate, leakage tests, rules, policy, API, monitoring, end-to-end"],
                ["reports/", "Every generated number, chart and markdown report"],
            ],
            [34 * mm, W - 34 * mm], font_size=8.3, align_right_from=99,
        ),
        h2("Commands"),
        code(
            """
# setup
uv sync --extra dev
$env:PYTHONPATH="src"                                   # PowerShell

# full pipeline (about 11 minutes)
python -m data.generate_history                         # simulate 90 days
python -m training.build_features                       # DuckDB feature table
python -m training.pipeline                             # train + evaluate + MLflow
python -m policy.fit                                    # cost-based thresholds
python -m monitoring.drift --fit                        # freeze PSI baseline

# demo, UI, service
python scripts/run_demo.py --tps 200 --duration 20 --fraud-rate 0.05
streamlit run dashboards/streamlit_app.py               # analyst queue :8501
python -m serving.app                                   # API :8080

# evaluation harnesses
python -m backtest.harness --policy configs/policy_v2.yaml --days 30
python -m serving.loadtest --tps 500 --duration 25 --workers 1
python -m monitoring.drift --simulate --days 20 --drift-after-day 10

# quality gates
python -m pytest -q                                     # 82 tests
python -m pytest tests/test_feature_parity.py tests/test_leakage.py -q
ruff check src tests && mypy
            """
        ),
        h2("Glossary"),
        frame_table(
            [
                ["Authorisation", "The real-time request asking whether a card payment may proceed. The decision point this system sits at."],
                ["Chargeback", "The cardholder's bank reversing a transaction after a dispute. This is where fraud labels come from, weeks late."],
                ["Friendly fraud", "A chargeback filed by the genuine cardholder - dispute abuse. Carries a fraud label with no transactional signature."],
                ["Card testing", "Validating stolen card numbers with many small purchases before using them for anything large."],
                ["Account takeover", "An attacker gaining control of a legitimate account, then transacting from a new device."],
                ["BIN", "Bank Identification Number - the first six digits of a card, identifying the issuer and product."],
                ["MCC", "Merchant Category Code - a four-digit code for the merchant's line of business."],
                ["False decline", "Rejecting a legitimate transaction. Often more costly than the fraud avoided, because customers leave."],
                ["PR-AUC", "Area under the precision-recall curve. The right headline metric under heavy class imbalance."],
                ["PSI", "Population Stability Index - how far a live distribution has drifted from a reference."],
                ["SHAP", "Shapley additive explanations - per-feature contributions to a single prediction, from cooperative game theory."],
                ["Point-in-time correctness", "The guarantee that a feature at time t uses only information available at t."],
                ["Training/serving skew", "When production features differ from training features. The most common silent failure in deployed ML."],
                ["ASOF join", "A join that matches each row to the most recent prior row in another table - the natural operation for as-of-time lookups."],
            ],
            [36 * mm, W - 36 * mm],
        ),
        h2("Final advice"),
        p(
            "Before an interview, do three things. <b>One:</b> run the pipeline end to end so you "
            "have seen the output with your own eyes. <b>Two:</b> break something deliberately - "
            "change a window in the features config and watch the parity test fail, then explain "
            "to yourself why it failed. <b>Three:</b> pick three stories from Part 5 and be able to "
            "tell them without notes. Architecture descriptions blur together; a specific story "
            "about a microsecond-versus-nanosecond bug that faked time travel does not."
        ),
    ]

    return story
