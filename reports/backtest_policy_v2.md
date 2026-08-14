# Backtest: policy_v2 vs policy_v1

Window: 2025-03-02 00:00:03 -> 2025-03-31 23:59:55 (274,263 transactions, 1,835 frauds, Rs.18,909,993 at risk)

| metric | incumbent | candidate |
|---|---:|---:|
| review rate | 0.0212 | 0.0441 |
| decline rate | 0.0090 | 0.0168 |
| fraud stopped | 1,471 | 1,491 |
| fraud value stopped | 18,028,409 | 18,108,106 |
| cost per transaction | -32.2733 | -28.3399 |

## What changes

- decisions changed: **9,034** (3.294%)
- additional fraud caught: **23** (Rs.90,045)
- fraud newly missed: 3 (Rs.10,348)
- additional false declines: 2,221
- false declines recovered: 64
- additional reviews queued: 6,291

**Net expected annual value: Rs.-196,666,771 -> DO NOT SHIP**

## Decision transitions

|         |   APPROVE |   REVIEW |   DECLINE |
|:--------|----------:|---------:|----------:|
| APPROVE |    257475 |     6627 |      1897 |
| REVIEW  |        96 |     5384 |       327 |
| DECLINE |         0 |       87 |      2370 |

## By fraud typology

| fraud_type         |   frauds |   caught_incumbent |   caught_candidate |
|:-------------------|---------:|-------------------:|-------------------:|
| account_takeover   |      418 |                418 |                418 |
| card_testing       |      435 |                435 |                435 |
| friendly_fraud     |      362 |                 20 |                 27 |
| merchant_collusion |      324 |                322 |                322 |
| slow_bleed         |      296 |                276 |                289 |
