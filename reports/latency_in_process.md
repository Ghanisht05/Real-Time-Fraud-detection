# Latency (in_process, 90 TPS achieved)

12,498 requests over 138.44s. Budget: p99 < 50.0ms -> **MET**

| percentile | latency (ms) |
|---|---:|
| p50 | 8.20 |
| p90 | 16.33 |
| p95 | 16.72 |
| p99 | 17.75 |
| p99.9 | 25.09 |
| max | 568.08 |

## Where the time goes

| stage | mean (ms) | p99 (ms) |
|---|---:|---:|
| feature_fetch | 5.728 | 7.060 |
| inference | 1.929 | 2.859 |
| policy | 0.135 | 0.217 |
| reason_codes | 3.071 | 8.552 |

## Histogram

| bucket (ms) | count | share |
|---|---:|---:|
| 5-8 | 5,389 | 43.12% |
| 8-10 | 2,327 | 18.62% |
| 10-15 | 165 | 1.32% |
| 15-20 | 4,587 | 36.70% |
| 20-25 | 16 | 0.13% |
| 25-30 | 4 | 0.03% |
| 30-40 | 4 | 0.03% |
| 40-50 | 3 | 0.02% |
| 50-75 | 2 | 0.02% |
| 250-1000 | 1 | 0.01% |
