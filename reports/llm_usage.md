# LLM usage

- Observed turns with call instrumentation: 85/85.
- Observed sessions: 30.
- Completion requests per instrumented turn: 0.624 (0: 32, 1: 53).
- Turns with a completion request: 53/85 (62.4%).
- Local completion cache hits: 0/53 (0.0%) (cache status known for 53/53 requests).

| Provider tokens | Observations with counts | Mean | p90 |
|---|---:|---:|---:|
| Input per request | 10/53 | 1465.30 | 1533 |
| Input per session | 10/30 | 1315.40 | 2978 |
| Output per request | 10/53 | 90.30 | 100 |
| Output per session | 10/30 | 83.20 | 196 |
| Total per request | 10/53 | 1555.60 | 1634 |
| Total per session | 10/30 | 1398.60 | 3174 |

A completion request includes failed requests and local cache hits. Cached replies consume zero provider tokens on that turn. Missing provider counts and legacy turns are unknown. A session total requires counts for every observed turn in that session. p90 is the nearest-rank percentile.
