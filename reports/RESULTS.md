# Results

Every number on this page is written by a script in this repository. Regenerate the lot with `make all && make loadtest && make drift && make backtest`.

## Dataset and split

| window | rows | frauds | fraud rate | from | to |
|---|---:|---:|---:|---|---|
| train | 575,950 | 4,054 | 0.7039% | 2025-01-01 | 2025-03-05 |
| validation | 123,418 | 896 | 0.7260% | 2025-03-05 | 2025-03-18 |
| test | 123,418 | 808 | 0.6547% | 2025-03-18 | 2025-03-31 |

Entity overlap between train and test: `card_id_seen_in_train` 100.0%, `device_id_seen_in_train` 99.8%. This is why a card-grouped run is reported alongside the out-of-time one.

## Model performance (test window, scored once)

| model | PR-AUC | ROC-AUC | recall @1% review | recall @0.1% decline | value detection @1% | alerts per fraud |
|---|---:|---:|---:|---:|---:|---:|
| lgbm_v1 | 0.7656 | 0.8946 | 0.7772 | 0.1522 | 0.9573 | 2.0 |
| logreg_v1 | 0.4774 | 0.8816 | 0.6077 | 0.1275 | 0.9024 | 2.5 |

Card-grouped split (no card appears in two windows): PR-AUC **0.8097**. The gap against the out-of-time number is the size of the entity-memorisation effect.

### Top features by gain

| feature | gain |
|---|---:|
| amount | 527 |
| card_amount_zscore_30d | 357 |
| card_implied_kmh_since_last_txn | 327 |
| card_km_since_last_txn | 325 |
| merchant_amount_mean_24h | 309 |
| merchant_amount_mean_7d | 308 |
| device_seconds_since_last_txn | 301 |
| merchant_amount_mean_30d | 280 |
| card_amount_ratio_mean_7d | 274 |
| device_txn_count_30d | 262 |
| card_amount_std_30d | 262 |
| card_seconds_since_last_txn | 244 |
| device_amount_mean_30d | 227 |
| ip_amount_mean_30d | 218 |
| merchant_amount_sum_24h | 217 |

## Operating point (cost-optimised, fitted on validation)

| amount band | review threshold | decline threshold | review rate | decline rate | rows |
|---|---:|---:|---:|---:|---:|
| micro | 0.119 | 0.312 | 0.0002 | 0.0067 | 58,085 |
| standard | 0.020 | 0.353 | 0.0060 | 0.0035 | 61,972 |
| high | 0.040 | 0.111 | 0.0099 | 0.0362 | 3,345 |
| premium | 0.119 | 0.312 | 0.0000 | 0.0000 | 16 |

![threshold sweep](threshold_sweep.png)

## Rules vs model vs hybrid (test window)

| strategy   |   review_rate |   decline_rate |   fraud_recall |   value_detection_rate |   precision |   alert_to_fraud_ratio |   cost_per_txn |   expected_annual_cost |   annual_saving_vs_approve_all |
|:-----------|--------------:|---------------:|---------------:|-----------------------:|------------:|-----------------------:|---------------:|-----------------------:|-------------------------------:|
| rules_only |        0.0186 |         0.0038 |         0.0903 |                 0.0826 |      0.0264 |                37.9178 |        71.3893 |        3569462805.3141 |                 157891100.8828 |
| model_only |        0.0027 |         0.0048 |         0.7661 |                 0.9540 |      0.6692 |                 1.4943 |       -35.1642 |       -1758211912.3325 |                5485565818.5293 |
| hybrid     |        0.0208 |         0.0084 |         0.7723 |                 0.9598 |      0.1731 |                 5.7772 |       -30.7560 |       -1537801394.7722 |                5265155300.9691 |

## Latency (in_process, 90 TPS)

| percentile | ms |
|---|---:|
| p50 | 8.20 |
| p90 | 16.33 |
| p95 | 16.72 |
| p99 | 17.75 |
| p99.9 | 25.09 |

Budget p99 < 50ms: **MET**

| stage | mean ms | p99 ms |
|---|---:|---:|
| feature_fetch | 5.728 | 7.060 |
| inference | 1.929 | 2.859 |
| policy | 0.135 | 0.217 |
| reason_codes | 3.071 | 8.552 |

## Drift detection

Fraud mix shifted at `2025-01-11 00:00:16.925000+00:00`; PSI alert raised at `2025-01-11 00:38:21.601000+00:00` = **38.1 minutes** of stream time (threshold PSI > 0.2).

| feature                         |    psi | status   |   baseline_mean |   current_mean |
|:--------------------------------|-------:|:---------|----------------:|---------------:|
| card_distinct_merchant_30d      | 1.2431 | alert    |          6.4738 |        14.5201 |
| card_amount_zscore_30d          | 0.3116 | alert    |          0.7203 |         0.2152 |
| card_implied_kmh_since_last_txn | 0.3035 | alert    |        657.1292 |       463.9476 |
| device_distinct_card_30d        | 0.2855 | alert    |          0.9112 |         1.0065 |
| card_amount_sum_24h             | 0.0026 | stable   |       5918.1457 |      6318.9112 |
| card_txn_count_24h              | 0.0023 | stable   |          2.8031 |         2.9016 |
| hour_sin                        | 0.0007 | stable   |         -0.2330 |        -0.2351 |
| amount                          | 0.0005 | stable   |       2119.2570 |      2176.8577 |

## Policy backtests

- **policy_v2** vs policy_v1: 9,034 decisions changed, +23 fraud caught (Rs.90,045), +2,221 false declines, net Rs.-196,666,771/yr -> **DO NOT SHIP**

Threshold fit covered 123,418 test transactions (808 frauds).

