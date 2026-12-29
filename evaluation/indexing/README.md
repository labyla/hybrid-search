# Incremental indexing check

Run `python evaluation/indexing/measure.py` from the repository with the chosen source tree first on PYTHONPATH, Linux dependencies available and BGE-M3 INT8 mounted at /model. Each invocation uses a fresh temporary directory. Compare the source before P2.1–P2.3 (base.jsonl) with the combined changes (full.jsonl).

The script generates 32 distinct single-chunk text files of varying lengths. Each stage continues from the preceding index. Time includes opening and closing Milvus Lite inside index(), with the model preloaded. A separate full status check follows every stage. Calls count embed() requests, excluding the model's initialization probe.

| Stage | Base seconds | Full seconds | Parsed files | Embedded inputs | Model calls |
|---|---:|---:|---:|---:|---:|
| Initial | 12.8482 | 10.8757 | 32 → 32 | 32 → 32 | 32 → 6 |
| Unchanged | 0.7208 | 0.7211 | 32 → 0 | 0 → 0 | 0 → 0 |
| Rename all | 10.4019 | 0.7133 | 32 → 32 | 32 → 0 | 32 → 0 |
| Edit one | 0.7116 | 0.7238 | 32 → 1 | 1 → 1 | 1 → 1 |
| Copy one | 0.7143 | 0.7199 | 33 → 1 | 1 → 0 | 1 → 0 |

One run per version on a shared host with overlapping tests. The script measures indexing work on synthetic inputs. Small timing differences may reflect noise. Retrieval quality, returned context, cold CLI startup and large repositories require separate measurements.
