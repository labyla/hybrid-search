# P1 code search evaluation

> Historical experiment. Some options below have been retired. The original runners, patches and setup instructions are archived separately in `hybridsearch-experiments.zip`. Recompute the saved metrics with `python3 evaluation/p1/report.py`. See [current search options](../../docs/cli.md#optional-hybrid-code-navigation).

[Protocol](PLAN.md) · [100 new queries](queries.tsv) · [60 regression queries](../p0/queries.tsv) · [Metrics and paired comparisons](summary.json) · [Recorded ranks and ranges](raw/)

## Design

The new corpus is a disjoint sample of ten CPython 3.13.13 standard library modules. The 100 manually authored English and Russian source questions include 40 behavior descriptions, 40 caller and definition pairs, 10 definitions and 10 usages. The regression corpus reproduces the [P0 snapshot](../p0/README.md) of 36 files. Query and corpus hashes are checked by the runner. The labels were frozen before implementing P1. This is a source-based benchmark, without user traffic or agent edits. The task mix differs across sets. Examples share modules and sometimes functions. The old set informed the design and is not independent.

All configurations use the P0 hybrid settings with symbols, links and five results. Run-time options default to off. Letters in the logs identify the changes.

- **P** is P1.5, bidirectional scoring of uniquely resolved calls and definitions. The score adds four for an exact name, two per shared target term, and evidence from both endpoint ranks. For implicit matches it requires a term and at least one endpoint in range. A complete pair is promoted atomically. Generic lowercase prose receives less aggressive symbol matching.
- **A** is P1.4, Python AST declaration grouping, including decorators, plus neighboring and same-function call lookup. It requires a separate index. Ordinary text splitting handles long groups and parse failures. The two parts of A were measured together.
- **E** is P1.1, a session-local inverted index. Local line terms, Python scope terms and module stem terms receive weights 1, 0.65 and 0.35 multiplied by inverse document frequency across lines. The implementation uses lexical context without changing stored vectors or appending metadata to snippets. It does not translate Russian terms.

All eight combinations use BGE-M3 INT8 ONNX CPU and Milvus Lite with the local source mounted over the packaged implementation. Three passes per configuration use fresh query embeddings in warm sessions. Tree order reverses in the middle pass. Query order and the four options per tree are shuffled together. No parameter tuning between passes. Different physical indexes are timed in separate processes, so small latency differences can reflect machine load.

Top-1 and Top-5 count questions for which **all** required file, range and stripped anchor text checks pass within the cutoff. MRR is the mean reciprocal rank of the last required anchor, zero for incomplete results. Quality uses the first pass. Latency uses the median of three passes per query, then median and nearest-rank p95 across queries. It excludes process launch, model load, index construction, structural preparation, scoring the benchmark and token counting. Context is mean summed UTF-8 bytes and BGE-M3 tokens across snippet bodies, without padding or special tokens. The JSON hit array size is also recorded. Agent prompt tokens, follow-up reads and end-to-end task success are unmeasured.

## New sample of 100

| Options | Top-1 | Top-5 | Behavior @5 | Pairs @5 | MRR | Median ms | p95 ms | Bytes | Tokens | Gained / lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 29 | 73 | 28/40 | 27/40 | 0.4598 | 21.181 | 26.9 | 7322 | 2122 | — |
| P | 31 | 75 | 27/40 | 30/40 | 0.4818 | 21.581 | 27.739 | 7321 | 2118 | 3 / 1 |
| A | 32 | 77 | 25/40 | 32/40 | 0.5093 | 21.87 | 26.918 | 6075 | 1731 | 12 / 8 |
| E | 27 | 72 | 27/40 | 27/40 | 0.4432 | 21.7 | 27.94 | 7323 | 2125 | 1 / 2 |
| AP | 32 | 77 | 25/40 | 32/40 | 0.5217 | 23.078 | 29.766 | 6111 | 1737 | 11 / 7 |
| PE | 29 | 75 | 26/40 | 31/40 | 0.4737 | 22.166 | 26.319 | 7321 | 2120 | 5 / 3 |
| AE | 33 | 76 | 25/40 | 31/40 | 0.5017 | 22.069 | 29.523 | 6071 | 1727 | 11 / 8 |
| APE | 31 | 75 | 25/40 | 30/40 | 0.5007 | 22.867 | 31.949 | 6151 | 1745 | 9 / 7 |

The ordinary index had 267 chunks. Median session preparation took 48.76 ms for navigation and an extra 73.86 ms for enrichment.
The AST index had 341 chunks. Median session preparation took 48.02 ms for navigation and an extra 73.42 ms for enrichment.

The paired 95% bootstrap interval for AP versus base was -4.0 to 12.0 percentage points.

## Regression sample of 60

| Options | Top-1 | Top-5 | Behavior @5 | Pairs @5 | MRR | Median ms | p95 ms | Bytes | Tokens | Gained / lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 36 | 51 | 5/10 | 11/15 | 0.6989 | 17.475 | 23.525 | 7047 | 2141 | — |
| P | 38 | 52 | 5/10 | 12/15 | 0.7331 | 17.038 | 21.857 | 7038 | 2133 | 1 / 0 |
| A | 34 | 50 | 3/10 | 13/15 | 0.6894 | 16.695 | 21.614 | 5724 | 1728 | 2 / 3 |
| E | 35 | 51 | 5/10 | 11/15 | 0.6947 | 17.549 | 21.922 | 7062 | 2145 | 0 / 0 |
| AP | 37 | 52 | 5/10 | 13/15 | 0.7339 | 17.556 | 23.946 | 5749 | 1734 | 3 / 2 |
| PE | 38 | 52 | 5/10 | 12/15 | 0.7358 | 17.491 | 24.191 | 7037 | 2134 | 1 / 0 |
| AE | 34 | 50 | 3/10 | 13/15 | 0.6853 | 17.767 | 21.871 | 5733 | 1731 | 2 / 3 |
| APE | 37 | 52 | 5/10 | 13/15 | 0.7339 | 18.221 | 23.754 | 5743 | 1733 | 3 / 2 |

The ordinary index had 304 chunks. Median session preparation took 68.13 ms for navigation and an extra 91.33 ms for enrichment.
The AST index had 386 chunks. Median session preparation took 65.52 ms for navigation and an extra 104.62 ms for enrichment.

The paired 95% bootstrap interval for AP versus base was -5.0 to 8.33 percentage points.

## Interpretation

For pair-heavy Python navigation, AP combines the highest observed Top-5 on both sets. Its improvement is uncertain. On the new set AP gained eleven questions and lost seven. Five more pairs and two more named tasks were complete, while three fewer behavior descriptions succeeded. The result falls short of the proposed 80% behavior and 90% overall targets. For plain behavior questions use the ordinary P0 index. Switching chunk layouts requires a separate index or a rebuild.

E did not justify its preparation cost on these corpora. On new Q49 and Q55, adding E to AP retained the caller at rank one but lost the required definition. For example, on Q55 the second hit changed from ipaddress.py lines 164–199 to lines 200–237. No post-hoc corrections were applied. On regression Q54 and Q59, AP recovered both anchors at ranks one and two. It lost Q31 and Q42 versus the concurrent baseline.

The original published P0 measurement was 50/60. Rebuilding the same sources for this run produced 51/60 with the same search settings. On Q58 the required second snippet appeared at rank five. Q59's first anchor moved from fifth to fourth without completing the pair. The cause of the cross-build differences was not isolated. Compare against the current control. All target ranks were stable within the three passes of each current configuration.
