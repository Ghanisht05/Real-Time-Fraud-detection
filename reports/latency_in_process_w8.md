# Latency (in_process_w8, 91 TPS achieved)

10,000 requests over 110.05s. Budget: p99 < 50.0ms -> **MISSED**

| percentile | latency (ms) |
|---|---:|
| p50 | 86.67 |
| p90 | 94.32 |
| p95 | 96.55 |
| p99 | 105.88 |
| p99.9 | 149.93 |
| max | 603.84 |

## Where the time goes

| stage | mean (ms) | p99 (ms) |
|---|---:|---:|
| feature_fetch | 81.690 | 95.567 |
| inference | 3.046 | 8.439 |
| policy | 0.140 | 0.222 |
| reason_codes | 2.892 | 11.476 |

## Histogram

| bucket (ms) | count | share |
|---|---:|---:|
| 8-10 | 1 | 0.01% |
| 10-15 | 1 | 0.01% |
| 15-20 | 4 | 0.04% |
| 40-50 | 6 | 0.06% |
| 50-75 | 39 | 0.39% |
| 75-100 | 9,718 | 97.18% |
| 100-250 | 223 | 2.23% |
| 250-1000 | 8 | 0.08% |
