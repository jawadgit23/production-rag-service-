# Evaluation results (groq)

Generated 2026-11-29 21:17 UTC. Embedding: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, LLM: `openai/gpt-oss-20b`, top-K=5, threshold=0.38.

| Config | Chunks | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | Refuses unanswerable | Answers answerable | Ingest s | Retrieval p50 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| A_500_75 | 19 | 0.9167 | 0.9583 | 0.9583 | 0.9583 | 0.9375 | 1.0 | 0.9583 | 10.24 | 14.83 |
| B_700_100 | 19 | 0.9167 | 0.9583 | 0.9583 | 0.9583 | 0.9375 | - | - | 2.32 | 12.4 |
| C_300_50 | 19 | 0.9167 | 0.9583 | 0.9583 | 0.9583 | 0.9375 | - | - | 2.44 | 12.49 |

**Winner by MRR then Recall@5:** `A_500_75`

## By question type (best config)

| Type | Hit@5 | Recall@5 | MRR |
|---|---|---|---|
| contradictory | 1.0 | 1.0 | 1.0 |
| direct | 1.0 | 1.0 | 0.95 |
| multi_part | 0.8 | 0.8 | 0.8 |
| multilingual | 1.0 | 1.0 | 1.0 |
| reworded | 1.0 | 1.0 | 1.0 |

## Threshold calibration (A_500_75)

| Threshold | Answerable pass | Unanswerable refused | Balanced acc. |
|---|---|---|---|
| 0.1 | 1.0 | 0.2 | 0.6 |
| 0.15 | 1.0 | 0.2 | 0.6 |
| 0.2 | 1.0 | 0.4 | 0.7 |
| 0.25 | 1.0 | 0.4 | 0.7 |
| 0.3 | 1.0 | 0.6 | 0.8 |
| 0.35 | 0.958 | 1.0 | 0.979 |
| 0.4 | 0.958 | 1.0 | 0.979 |
| 0.45 | 0.708 | 1.0 | 0.854 |
| 0.5 | 0.708 | 1.0 | 0.854 |
| 0.55 | 0.625 | 1.0 | 0.812 |
| 0.6 | 0.542 | 1.0 | 0.771 |
| 0.65 | 0.333 | 1.0 | 0.667 |
| 0.7 | 0.25 | 1.0 | 0.625 |
| 0.75 | 0.083 | 1.0 | 0.542 |
| 0.8 | 0.0 | 1.0 | 0.5 |
| 0.85 | 0.0 | 1.0 | 0.5 |
| 0.9 | 0.0 | 1.0 | 0.5 |

Best balanced accuracy at threshold **0.35**.

## Retrieval failures (relevant chunk not in top 5), every config

- `A_500_75`: `q20` (multi_part, top file `llm_prompting.docx`)
- `B_700_100`: `q20` (multi_part, top file `llm_prompting.docx`)
- `C_300_50`: `q20` (multi_part, top file `llm_prompting.docx`)

## Answerable questions that were refused (A_500_75)

- `q20` (multi_part): below_similarity_threshold, top score 0.31

Judge vs human: 1.0 agreement, Cohen's kappa 1.0 on 12 labelled answers.
