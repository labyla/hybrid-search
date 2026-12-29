# P2.4 embedding profiles

[Protocol](PLAN.md) · [Reproduction](REPRODUCE.md) · [English queries](english.tsv) · [Build measurements](build.jsonl) · [Raw ranks](runs.jsonl) · [Summary](summary.json)

The 360 previously used tasks span four independent indexes per profile. The 260 Python tasks use AST chunks and 100 tasks across ten other languages use Tree-sitter. All profiles indexed the same 1,324 chunks. The cache deduplicated one input. These are regression results on known questions. They do not measure end-to-end agent success.

## Indexing

| Profile | Total seconds | Peak process MiB | ONNX batches | Truncated inputs |
|---|---:|---:|---:|---:|
| BGE-M3 | 565.55 | 1655 | 422 | 0 |
| Jina Code | 225.09 | 1026 | 368 | 0 |
| E5 Small | 115.24 | 974 | 405 | 41 |

Each sum includes four cold index builds and model initialization. RSS is the maximum across the four Python processes, excluding separate Milvus workers. Native macOS CPU times are not comparable to the prior Docker benchmark. The observed batch sizes ranged from 1 to 11 with a padded limit of 1,536 tokens. None of the native builds exceeded this limit. A single input above budget is allowed to run alone.

## Search

One warm search per model, phrasing and pass gave 4,410 timed searches. All anchor ranks were stable over three passes. There were 230 original English questions and 130 Russian questions, each with a separate English rendering written by the agent. The English condition uses the original 230 results and replaces the other 130. Fusion reuses each model's five returned hits. Its times are the sum of both searches and the timed merge. Scores require all target lines. Context uses the BGE tokenizer on five bodies only.

| Profile | Wording | Top-1 /360 | Top-5 /360 | Behavior /130 | Pair /115 | MRR | Median ms | p95 ms | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bge-m3 | original | 138 | 287 | 82 | 92 | 0.5516 | 29.20 | 39.74 | 1756 |
| jina-code | original | 127 | 267 | 63 | 92 | 0.5157 | 15.83 | 26.55 | 1665 |
| e5-small | original | 133 | 271 | 70 | 90 | 0.5370 | 9.98 | 15.34 | 1723 |
| bge-m3+jina-code | original | 138 | 288 | 81 | 95 | 0.5563 | 46.41 | 62.70 | 1712 |
| bge-m3+e5-small | original | 138 | 287 | 84 | 91 | 0.5536 | 40.08 | 53.14 | 1738 |
| jina-code+e5-small | original | 131 | 274 | 71 | 92 | 0.5348 | 26.57 | 39.35 | 1686 |
| bge-m3 | english | 142 | 299 | 94 | 93 | 0.5732 | 29.47 | 39.74 | 1760 |
| jina-code | english | 141 | 292 | 89 | 93 | 0.5682 | 14.56 | 20.70 | 1707 |
| e5-small | english | 140 | 288 | 88 | 90 | 0.5664 | 9.94 | 15.30 | 1738 |
| bge-m3+jina-code | english | 144 | 300 | 95 | 95 | 0.5814 | 44.23 | 60.11 | 1725 |
| bge-m3+e5-small | english | 141 | 298 | 96 | 91 | 0.5731 | 40.08 | 53.23 | 1749 |
| jina-code+e5-small | english | 144 | 295 | 93 | 92 | 0.5780 | 24.87 | 35.67 | 1717 |

## English wording on the 130 paired tasks

| Profile | Original Top-5 | English Top-5 | Won | Lost | Behavior subset /51 |
|---|---:|---:|---:|---:|---:|
| BGE-M3 | 96 | 108 | 17 | 5 | 22 → 34 |
| Jina Code | 77 | 102 | 29 | 4 | 3 → 29 |
| E5 Small | 89 | 106 | 21 | 4 | 15 → 33 |

BGE-M3 gained 9.2 percentage points on these tasks (paired query bootstrap 95% interval +2.3 to +16.2). Most of the benefit came from behavior descriptions. Keep exact identifiers and literal strings. The stored translations are an evaluation fixture. Runtime use relies on the agent supplying an English rendering. Translation time and agent token costs are excluded.

## Decision

Keep BGE-M3 as the default. Consider E5 for latency-sensitive deployments with short inputs. With English wording Jina Code offers a middle ground. BGE-M3 plus Jina gained ten and lost nine compared with English BGE-M3 alone (95% interval −2.2 to +2.8 percentage points). It requires both indexes. Keep this experiment outside default search. The comparisons share files and query authors. The intervals do not account for clustered files or multiple comparisons.

## Token budget control

[Fixed-size run](control.jsonl) on BGE-M3 and the 100 Tree-sitter tasks, using the same local runtime and source snapshot. Each condition had one fresh index build. The control caps batch size at four with a nonbinding budget. Both conditions retain the existing character-length grouping.

| Setting | Seconds | Peak MiB | Largest padded batch in tokens | ONNX batches | Top-1 | Top-5 | Mean context tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed cap of 4 | 145.27 | 2430 | 4568 | 67 | 45 | 88 | 1811.1 |
| Adaptive, budget 1536 | 123.14 | 1655 | 1527 | 88 | 46 | 88 | 1811.9 |

Peak RSS fell by 31.9% and the measured build was 15.2% shorter. Eleven questions changed anchor ranks. No question changed strict Top-5 status. The measurements do not establish that the earlier Docker exit was caused by memory exhaustion.
