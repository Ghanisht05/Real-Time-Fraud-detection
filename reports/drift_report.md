# Drift detection

Fraud mix shifted at day 10 of 20 (2025-01-11 00:00:16.925000+00:00).

- alert threshold: PSI > 0.2
- detected: 2025-01-11 00:38:21.601000+00:00
- time to detect: 38.1 minutes of stream time

## PSI, pre-drift window vs post-drift window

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
| amount_log                      | 0.0005 | stable   |          7.0190 |         7.0335 |
| card_txn_count_1h               | 0.0002 | stable   |          0.9115 |         0.8775 |
| te_merchant_id                  | 0.0002 | stable   |          0.0132 |         0.0132 |
| is_cross_border                 | 0.0000 | stable   |          0.0182 |         0.0204 |
| graph_component_fraud_rate      | 0.0000 | stable   |          0.0000 |         0.0002 |
| is_high_risk_mcc                | 0.0000 | stable   |          0.1550 |         0.1541 |
