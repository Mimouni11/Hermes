# LLM usage

- Observed turns with call instrumentation: 0/25.
- Observed sessions: 7.
- Completion requests per instrumented turn: — (0: 0, 1: 0).
- Turns with a completion request: —.
- Local completion cache hits: — (cache status known for 0/0 requests).

| Provider tokens | Observations with counts | Mean | p90 |
|---|---:|---:|---:|
| Input per request | 0/0 | — | — |
| Input per session | 0/7 | — | — |
| Output per request | 0/0 | — | — |
| Output per session | 0/7 | — | — |
| Total per request | 0/0 | — | — |
| Total per session | 0/7 | — | — |

A completion request includes failed requests and local cache hits. Cached replies consume zero provider tokens on that turn. Missing provider counts and legacy turns are unknown. A session total requires counts for every observed turn in that session. p90 is the nearest-rank percentile.
