# Profile comparison

Reuse the four existing task sets without fitting. Freeze the 130 agent-authored English rewrites before querying. Preserve the 230 existing English questions. Evaluate full English replacement and the original question on the same index, with no translation service. The cost of authoring the English text is outside timing.

Create one fresh index per profile and corpus, with Python AST or Tree-sitter enabled, default batch limit 32 and padded token budget 1536. Record elapsed index() time including model startup, OS peak process RSS, actual batch shapes, truncation counts and chunk counts. Exclude the dimension probe from batch counts. Use one process per build on native macOS. Run all models sequentially.

Use symbols and ranked pairs with five hits. Shuffle tasks and model order deterministically in three warm passes. Time complete session searches, excluding warm-up, grading and token counting. Compute per-task median latency then median and nearest-rank p95 over tasks. Score the first pass, recording rank stability. Count a strict success only if each anchor has the correct path, inclusive range and stripped text in the body. MRR uses completion rank. Measure context using BGE-M3 tokens without special tokens over each returned body.

Experiment with equal-weight reciprocal rank fusion (offset 60) on every pair of models. Merge five hits per model by relative path, range and content digest. Use the first model in profile order for ties. Keep five results, measure merge time and sum both sequential search times and merge. No model-specific tuning or adaptive routing. Report query-paired bootstrap intervals for differences in strict Top-5. Shared files and prior experiments limit generalization.
