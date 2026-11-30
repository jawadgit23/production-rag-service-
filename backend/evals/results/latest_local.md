# Evaluation results (local)

Generated 2026-11-28 16:07 UTC. Embedding: `local-hash (offline baseline)`, top-K=5, threshold=0.25.

| Config | Chunks | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | Refuses unanswerable | Answers answerable | Ingest s | Retrieval p50 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| A_500_75 | 19 | 0.7917 | 0.9167 | 0.9583 | 0.9583 | 0.8556 | 1.0 | 0.625 | 1.38 | 0.53 |
| B_700_100 | 19 | 0.7917 | 0.9167 | 0.9583 | 0.9583 | 0.8556 | - | - | 1.39 | 0.5 |
| C_80_15_stress | 25 | 0.7917 | 0.9167 | 0.9167 | 0.9167 | 0.8472 | - | - | 1.33 | 0.63 |

**Winner by MRR then Recall@5:** `A_500_75`

## By question type (best config)

| Type | Hit@5 | Recall@5 | MRR |
|---|---|---|---|
| contradictory | 1.0 | 1.0 | 1.0 |
| direct | 1.0 | 1.0 | 0.95 |
| multi_part | 1.0 | 1.0 | 0.9 |
| multilingual | 0.6667 | 0.6667 | 0.4444 |
| reworded | 1.0 | 1.0 | 0.84 |

## Threshold calibration (A_500_75)

| Threshold | Answerable pass | Unanswerable refused | Balanced acc. |
|---|---|---|---|
| 0.1 | 1.0 | 0.2 | 0.6 |
| 0.15 | 0.958 | 0.2 | 0.579 |
| 0.2 | 0.875 | 0.6 | 0.738 |
| 0.25 | 0.75 | 1.0 | 0.875 |
| 0.3 | 0.542 | 1.0 | 0.771 |
| 0.35 | 0.375 | 1.0 | 0.688 |
| 0.4 | 0.375 | 1.0 | 0.688 |
| 0.45 | 0.083 | 1.0 | 0.542 |
| 0.5 | 0.083 | 1.0 | 0.542 |
| 0.55 | 0.083 | 1.0 | 0.542 |
| 0.6 | 0.083 | 1.0 | 0.542 |
| 0.65 | 0.042 | 1.0 | 0.521 |
| 0.7 | 0.0 | 1.0 | 0.5 |
| 0.75 | 0.0 | 1.0 | 0.5 |
| 0.8 | 0.0 | 1.0 | 0.5 |
| 0.85 | 0.0 | 1.0 | 0.5 |
| 0.9 | 0.0 | 1.0 | 0.5 |

Best balanced accuracy at threshold **0.25**.

## Failures (best config)

- `q28` (multilingual): relevant chunk not in top 5; top file `agentic_ai_overview.pdf`

Judge control check: 0.0 accuracy over 8 known-answer pairs (positives 0.0, negatives 0.0, unparsable 8).
