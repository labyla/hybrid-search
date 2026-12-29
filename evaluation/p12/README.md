# Query expansion and cross-encoder evaluation

> Historical experiment. Some options below have been retired. The original runners, patches and setup instructions are archived separately in `hybridsearch-experiments.zip`. Recompute the saved metrics with `python3 evaluation/p12/report.py`. See [current search options](../../docs/cli.md#optional-hybrid-code-navigation).

[Frozen protocol](PLAN.md) · [100 new tasks](queries.tsv) · [P1 regression tasks](../p1/queries.tsv) · [P0 regression tasks](../p0/queries.tsv) · [Raw runs](raw/) · [Full summary](summary.json)

## Recommendation

Keep the existing AP configuration at depth five. Expansion plus depth 30 completed 135/160 regression tasks versus 131/160 for the control, but only 62/100 new tasks versus 68/100. At equal depth the classifier reduced the complete count by four on new questions and seven on the previous questions. Its small context differences did not offset the extra latency. Both additions are opt-in.

Ranks were stable within all three passes. The rebuilt P1 control scored 79/100 versus the historical 77/100. Q7 and Q14 entered at position five. The P0 regression control repeated 52/60. The source digests matched but the cause of the cross-build variance was not isolated. All comparisons use current controls.

## Scope

All conditions use hybrid retrieval, the AST index, symbol promotion, bidirectional pair ranking and five returned chunks. This is the recommended AP configuration from P1. The source snapshots were rebuilt and the control was measured alongside the treatments. The new questions are manually authored English and Russian tasks from twelve CPython 3.13.13 library files disjoint from P1 and P0. They cover 50 behaviors, 30 caller/definition pairs, 10 definitions and 10 usages with 130 distinct target lines. The two regression sets were searched against their own indexes. The pooled 160 rows are ordered P1 then P0 and weighted equally per task.

| Label | Candidate depth | Expansion | Cross-encoder |
|---|---:|---|---|
| base | 5 | Off | Off |
| X | 5 | On | Off |
| D | 30 | Off | Off |
| DX | 30 | On | Off |
| R | 30 | Off | On |
| XR | 30 | On | On |

P1.2 expands the lexical query with up to eight technical aliases. The original text always goes to the dense encoder and navigation logic. [Changed query IDs](changed.json) identify where the glossary applied. P1.3 scores each pair with local [MS MARCO TinyBERT L2 v2](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2/tree/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc) in ONNX INT8 ARM64, using two CPU threads, batches of eight and a 192-token pair cap. The classifier sees expanded text only in XR. Its ordering and retrieval ordering contribute equally via reciprocal ranks with offset 10. Symbol and pair promotions follow fusion. D versus R and DX versus XR isolate the reranking stage. Base versus R also includes the change in depth. Results apply to this classifier, cap and fusion, without assuming that all rerankers behave similarly.

## Measurement

Three randomized passes over all six configurations per question, using seed 277 plus pass number. The 4,680 timed searches include a fresh BGE-M3 INT8 embedding, Milvus Lite search and enabled postprocessing. All inference is local in Docker. Times are medians of three trials per query followed by the median and p95 across queries. They exclude indexing, process and model startup, navigation setup, scoring and context measurement. Unit tests ran on the host during part of the measurement. Prefer comparisons within each randomized corpus. Small speed differences may reflect scheduling.

Top-1 and Top-5 count questions with all required anchors in the first one or five results. A match needs file, line range and actual stripped line text. For pairs the last required rank determines success. MRR averages reciprocal completion rank with zero for misses. Quality uses the first pass. Returned context is mean UTF-8 bytes and BGE-M3 tokens summed over original snippet bodies without special tokens or padding. These counts exclude classifier input, CLI metadata and agent follow-up reads. The full summary includes the JSON hit array size, exact repeated line bytes, language groups, rank stability, paired deltas and 5,000-resample query bootstrap intervals. The intervals do not account for shared modules or multiple comparisons.

## New 100

| Label | Top-1 | Top-5 | Behavior @5 | Pairs @5 | MRR | Median ms | p95 ms | Bytes | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 24 | 68 | 25/50 | 23/30 | 0.4165 | 26.218 | 35.339 | 6247 | 1737 |
| X | 26 | 64 | 23/50 | 21/30 | 0.4057 | 25.835 | 34.456 | 6301 | 1742 |
| D | 25 | 65 | 23/50 | 23/30 | 0.4067 | 31.279 | 42.89 | 6308 | 1759 |
| DX | 26 | 62 | 21/50 | 22/30 | 0.3997 | 29.846 | 41.624 | 6317 | 1752 |
| R | 23 | 61 | 19/50 | 23/30 | 0.3822 | 61.496 | 72.437 | 6243 | 1745 |
| XR | 25 | 60 | 19/50 | 22/30 | 0.397 | 60.765 | 74.741 | 6216 | 1716 |

Index size was 334 chunks. Median setup per session was 58.2 ms for navigation and an extra 27.4 ms for classifier initialization.

For the 67 queries where the glossary changed the text, base and X completed 41 and 37 respectively.

| Comparison | Gained | Lost | Top-5 change, pp | Bootstrap 95% interval, pp | Paired median ms |
|---|---:|---:|---:|---|---:|
| X vs base | 4 | 8 | -4.00 | [-11.0, 3.0] | 0.18 |
| D vs base | 5 | 8 | -3.00 | [-10.0, 4.0] | 4.22 |
| DX vs base | 7 | 13 | -6.00 | [-15.0, 3.0] | 3.725 |
| R vs base | 4 | 11 | -7.00 | [-14.0, 0.0] | 34.511 |
| XR vs base | 7 | 15 | -8.00 | [-17.0, 1.0] | 34.027 |
| DX vs D | 4 | 7 | -3.00 | [-10.0, 3.0] | -0.76 |
| R vs D | 4 | 8 | -4.00 | [-11.0, 3.0] | 30.922 |
| XR vs DX | 2 | 4 | -2.00 | [-7.0, 3.0] | 31.475 |
| XR vs R | 4 | 5 | -1.00 | [-7.0, 5.0] | -0.014 |

## Previous 160

| Label | Top-1 | Top-5 | Behavior @5 | Pairs @5 | MRR | Median ms | p95 ms | Bytes | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 68 | 131 | 32/50 | 45/55 | 0.5972 | 23.456 | 33.979 | 5984 | 1736 |
| X | 66 | 131 | 34/50 | 43/55 | 0.5904 | 24.358 | 36.547 | 5990 | 1738 |
| D | 64 | 129 | 32/50 | 43/55 | 0.5761 | 27.926 | 50.622 | 6000 | 1747 |
| DX | 62 | 135 | 35/50 | 46/55 | 0.584 | 27.344 | 55.552 | 6049 | 1756 |
| R | 59 | 122 | 27/50 | 41/55 | 0.5341 | 62.706 | 87.179 | 5893 | 1729 |
| XR | 60 | 125 | 28/50 | 43/55 | 0.5474 | 62.08 | 86.794 | 5839 | 1710 |

For the 59 queries where the glossary changed the text, base and X completed 38 and 38 respectively.

| Comparison | Gained | Lost | Top-5 change, pp | Bootstrap 95% interval, pp | Paired median ms |
|---|---:|---:|---:|---|---:|
| X vs base | 2 | 2 | +0.00 | [-2.5, 2.5] | 0.367 |
| D vs base | 1 | 3 | -1.25 | [-3.75, 1.25] | 3.998 |
| DX vs base | 9 | 5 | +2.50 | [-1.88, 7.5] | 3.856 |
| R vs base | 0 | 9 | -5.62 | [-9.38, -2.5] | 37.41 |
| XR vs base | 4 | 10 | -3.75 | [-8.75, 0.62] | 38.449 |
| DX vs D | 8 | 2 | +3.75 | [0.0, 7.5] | 0.135 |
| R vs D | 1 | 8 | -4.38 | [-8.12, -0.62] | 32.968 |
| XR vs DX | 1 | 11 | -6.25 | [-10.62, -2.5] | 33.937 |
| XR vs R | 7 | 4 | +1.88 | [-1.88, 6.25] | 0.944 |

## Previous P1 set of 100

| Label | Top-1 | Top-5 | Behavior @5 | Pairs @5 | MRR | Median ms | p95 ms | Bytes | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 31 | 79 | 27/40 | 32/40 | 0.5152 | 25.613 | 34.874 | 6088 | 1729 |
| X | 29 | 80 | 29/40 | 31/40 | 0.5093 | 26.13 | 37.754 | 6097 | 1733 |
| D | 27 | 77 | 27/40 | 30/40 | 0.4798 | 34.201 | 59.702 | 6104 | 1742 |
| DX | 25 | 79 | 27/40 | 32/40 | 0.479 | 34.838 | 64.719 | 6158 | 1756 |
| R | 22 | 70 | 22/40 | 28/40 | 0.4142 | 66.087 | 92.822 | 6014 | 1734 |
| XR | 23 | 71 | 22/40 | 29/40 | 0.4272 | 66.989 | 94.175 | 5960 | 1717 |

Index size was 341 chunks. Median setup per session was 57.0 ms for navigation and an extra 29.3 ms for classifier initialization.

For the 45 queries where the glossary changed the text, base and X completed 30 and 31 respectively.

## Previous P0 set of 60

| Label | Top-1 | Top-5 | Behavior @5 | Pairs @5 | MRR | Median ms | p95 ms | Bytes | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 37 | 52 | 5/10 | 13/15 | 0.7339 | 20.618 | 26.767 | 5810 | 1747 |
| X | 37 | 51 | 5/10 | 12/15 | 0.7256 | 20.136 | 30.767 | 5812 | 1747 |
| D | 37 | 52 | 5/10 | 13/15 | 0.7367 | 21.526 | 42.071 | 5828 | 1754 |
| DX | 37 | 56 | 8/10 | 14/15 | 0.7589 | 21.913 | 44.129 | 5866 | 1757 |
| R | 37 | 52 | 5/10 | 13/15 | 0.7339 | 54.974 | 73.585 | 5693 | 1722 |
| XR | 37 | 54 | 6/10 | 14/15 | 0.7478 | 56.745 | 77.756 | 5636 | 1697 |

Index size was 386 chunks. Median setup per session was 85.8 ms for navigation and an extra 31.5 ms for classifier initialization.

For the 14 queries where the glossary changed the text, base and X completed 8 and 7 respectively.

## Reading the results

On the new set, using X at depth five recovered four tasks and lost eight. Q33 (compression method validation in a gzip header) moved from missing to second. Q20 (continuation after an INI option without a value) moved from first to missing. For the 25 Russian behavior questions, X completed nine versus eight for base. For the 25 English behavior questions, X completed fourteen versus seventeen for base. Language is identified by Cyrillic characters. These small subgroups are descriptive, not a basis for a language-specific default.

At depth 30, R recovered four tasks and lost eight relative to D. On Q74 the padded gzip wrapper call and definition moved to ranks one and two. On Q1 the shared stream check in _compression.py went from first to missing. Depth alone also matters. Q38 (a missing colon in a JSON object) was second at depth five and already absent from the returned five in D, before classifier scoring.

Potential limitations include broad glossary terms, an English classifier applied to bilingual code queries, truncation of long code chunks and differences between passage relevance and exact source evidence. These are hypotheses. No experiment here isolates the reason for individual classifier errors. The test corpus is Python only. No claim is made about production traffic or agent task success.
