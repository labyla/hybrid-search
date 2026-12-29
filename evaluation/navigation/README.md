# Adaptive output and cross-file retrieval

[Protocol](PLAN.md) · [Held-out questions](queries.tsv) · [Input hashes](inputs.json) · [Raw runs](runs.jsonl) · [Metrics](summary.json) · [Reproduce](REPRODUCE.md)

The new sample covers 100 English questions with 150 different target lines across 34 files from asyncio, email and tomllib in CPython 3.13.13. The files are disjoint from the previous 360 tasks. The 363 new chunks include all targets. All questions were written from the source and frozen before implementation. This sample intentionally emphasizes cross-file Python calls. It does not represent live agent traffic. JavaScript and TypeScript graph behavior is covered by targeted tests only.

The previous set contains 260 Python and 100 other-language questions. It uses the same BGE-M3 indexes and English formulations as the earlier [profile comparison](../profiles/README.md). Every variant uses symbols, ranked pairs and a maximum of five hits. The baseline already handles some named imports. Adaptive adds evidence-dependent result limits and trims overlapping edges. Graph resolves additional imports and uses caller and module names in pair ranking. Both options are query-time only.

The final run contains 5,520 timed searches. Each variant ran three times per question with the query re-embedded each time. Latencies cover warm searches within a shared session, including selection and filtering. Preparation, translation, scoring and counting tokens are excluded. The summary uses per-query median latency and nearest-rank p95. Top-5 means all required anchors were present within the returned list, including lists shorter than five. MRR uses the final required rank. Context counts BGE-M3 tokens in the bodies only. Agent costs for reading more source and generating an answer are outside scope.

## New 100

| Variant | Top-1 | Top-5 | MRR | Median ms | p95 ms | Hits | Tokens | Bytes | Won / lost vs base | 95% delta pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 25 | 78 | 0.459 | 23.599 | 30.891 | 5 | 1734.2 | 6062.5 | — | — |
| adaptive | 25 | 74 | 0.4445 | 23.715 | 31.809 | 4.09 | 1419.5 | 4973.8 | 0 / 4 | [-8.0, -1.0] |
| graph | 26 | 85 | 0.5317 | 24.208 | 32.008 | 5 | 1731.4 | 6044.7 | 8 / 1 | [2.0, 13.0] |
| both | 26 | 85 | 0.5317 | 23.771 | 30.861 | 3.73 | 1292.0 | 4513.7 | 8 / 1 | [2.0, 13.0] |

| Top-5 by task | Count | Base | Adaptive | Graph | Both |
|---|---:|---:|---:|---:|---:|
| behavior | 30 | 20 | 20 | 19 | 19 |
| cross | 40 | 30 | 26 | 38 | 38 |
| definition | 10 | 10 | 10 | 10 | 10 |
| local | 10 | 9 | 9 | 9 | 9 |
| usage | 10 | 9 | 9 | 9 | 9 |

## Previous 360

| Variant | Top-1 | Top-5 | MRR | Median ms | p95 ms | Hits | Tokens | Bytes | Won / lost vs base | 95% delta pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 142 | 299 | 0.5732 | 21.74 | 30.348 | 5 | 1760.5 | 6044.6 | — | — |
| adaptive | 142 | 295 | 0.571 | 21.253 | 32.096 | 3.9 | 1362.7 | 4718.7 | 0 / 4 | [-2.22, -0.28] |
| graph | 142 | 299 | 0.5732 | 21.72 | 30.855 | 5 | 1760.1 | 6044.4 | 0 / 0 | [0.0, 0.0] |
| both | 142 | 295 | 0.571 | 21.392 | 30.95 | 3.9 | 1362.4 | 4718.5 | 0 / 4 | [-2.22, -0.28] |

| Top-5 by task | Count | Base | Adaptive | Graph | Both |
|---|---:|---:|---:|---:|---:|
| behavior | 130 | 94 | 94 | 94 | 94 |
| definition | 55 | 55 | 55 | 55 | 55 |
| pair | 115 | 93 | 91 | 93 | 91 |
| test | 10 | 10 | 10 | 10 | 10 |
| usage | 50 | 47 | 45 | 47 | 45 |

## One-off navigation setup

| Corpus | Base ms | Graph ms | Base cross-file calls | Graph cross-file calls |
|---|---:|---:|---:|---:|
| heldout | 44.56 | 76.90 | 27 | 127 |
| trees | 39.40 | 42.47 | 0 | 0 |
| p0 | 64.57 | 107.07 | 462 | 458 |
| p1 | 73.15 | 132.52 | 0 | 5 |
| p12 | 84.63 | 86.75 | 4 | 7 |

These timings are single observations, with the baseline map built first. Calls count resolved call sites, not verified execution paths. The graph rejects some ambiguous candidates that earlier name matching accepted. Sessions build their maps lazily. Neither feature requires an index rebuild.

## Interpretation

- For Q62 the graph promotes both the call to new_event_loop and its Python definition. The baseline missed the definition. For Q44 the graph promoted another pair and the required missing-padding repair in email/header.py fell outside the list.
- Adaptive alone lost four new pairs. Graph plus adaptive retained all successful graph results on the new sample. The previous set lost P1 Q65, P1.2 Q99, Tree-sitter Q73 and Q95 with either adaptive variant. All four needed a fifth result. Shortening can cost an extra lookup.
- Prefer graph for cross-file questions with explicit names. Keep full depth for maximum recall. Use adaptive selectively when reducing context is worth a possible retry. Both features remain opt-in.

The intervals are paired bootstrap estimates by question. Shared modules and author-written queries limit interpretation. These results do not measure runtime type resolution, end-to-end agent success or concurrent search.
