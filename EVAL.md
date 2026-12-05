# EVAL.md: evaluation

> The provider is now selectable. For Groq use `PROVIDER=groq` (Groq LLM + local FastEmbed embeddings); RAGAS and the judge then use the Groq model. Results are written to `evals/results/latest_<provider>.md`. The offline baseline below is unchanged.

## What is measured
Two real runs are reported:
1. **Groq run (main result):** `openai/gpt-oss-20b` as LLM, local multilingual FastEmbed embeddings, run on 2026-11-29 with `--judge --judge-check --ragas --ragas-limit 6 --control-questions 4 --answer-limit 12`. This is the run the conclusions rely on.
2. **Offline baseline:** a keyword-hashing embedder with an extractive stand-in for the LLM. It validates the harness and gives a floor to beat; it is **not** the quality of the real system.

Langfuse tracing and judge-vs-human agreement are implemented but their results are marked below where they still need to be added. Nothing in this file is invented: every number comes from a run saved in `backend/evals/results/`.

## Golden dataset (`backend/evals/golden_dataset.json`)
29 hand-written questions over the 12-document corpus (`backend/evals/corpus`, regenerable with `python -m scripts.generate_corpus`):

| Type | Count | Notes |
|---|---|---|
| direct | 10 | single fact |
| reworded | 5 | different vocabulary from the source |
| multi_part | 5 | need 2 passages / sub-answers |
| unanswerable | 5 | corpus cannot answer, must refuse |
| contradictory | 1 | chunking guide (10–15 % overlap) vs legacy notes (25 %) |
| multilingual | 3 | Urdu/Arabic questions over English documents (reported separately) |

Each record has `question`, `reference_answer`, `answerable`, `source_documents` and `evidence`: short phrases that must appear in a retrieved chunk. Labelling by evidence phrase (instead of chunk ids) keeps labels valid when chunk size changes, so configurations are compared fairly.

## Metrics
- **Hit@K**: any evidence phrase appears in the top-K chunks. **Recall@K**: fraction of evidence phrases covered in the top K. **MRR**: 1/rank of the first chunk containing evidence.
- **Behaviour**: refusal rate on unanswerable questions and answer rate on answerable ones (similarity threshold gate + model refusal).
- **Answer quality** (when answers are generated): token-F1 vs the reference, citation accuracy (a cited chunk contains the evidence), lexical faithfulness proxy, optional LLM judge (`--judge`).

## Evaluation frameworks and why (all wired in)
| Framework | What it does here | Why chosen | Command |
|---|---|---|---|
| **Custom retrieval metrics** (`evals/metrics.py`) | Hit@K, Recall@K, MRR, refusal rate, citation accuracy, token-F1, faithfulness proxy | Deterministic, free, reproducible, label-stable across chunk sizes; the standard for retrieval quality | `python -m evals.run_evaluation` |
| **RAGAS** (`evals/ragas_eval.py`) | Faithfulness, answer relevancy, context precision, context recall on the winning config, judged by the configured LLM (Groq or Gemini) via LangChain wrappers | Industry-standard RAG metrics that need no hand-labelled chunk ids and score the *generation* side that retrieval metrics cannot | `python -m evals.run_evaluation --ragas` |
| **LLM-as-a-judge** (`evals/judge.py`) | Binary correctness of each answer against the reference answer | Catches paraphrased-but-correct answers that token-F1 penalises | `--judge` |
| **Langfuse** (`app/tracing.py`) | Traces every production question (each LangGraph node is a span, the LLM call is a *generation* with token usage), and logs per-question eval scores as Langfuse scores | Step-level latency/cost visibility and a score history across runs | set `LANGFUSE_*` keys; eval scores are pushed automatically |

### How the judge's reliability is checked
1. **Control pairs** (`--judge-check`): for every answerable question the judge sees the reference as the candidate (must say 1) and another question's reference (must say 0). Accuracy and unparsable replies are reported.
2. **Human agreement**: `--judge` exports `evals/results/judge_human_labelling.csv`; fill the `human` column (0/1) for ~12 answers yourself, then run `--judge-agreement <csv>` to get agreement and Cohen's kappa. Report both here. LLM-judge scores and RAGAS are supporting evidence, not ground truth.

**Status:** RAGAS, the LLM judge and the judge control check were run for real in the Groq run below. The offline baseline reports a judge control accuracy of 0.0 with every reply unparsable. That is expected: its stand-in is an extractive answerer, not a language model, so it cannot grade. Langfuse code is tested but was not run against a live Langfuse project, so no dashboard results are claimed.

## Offline baseline results (real run)
Generated 2026-11-23 23:01 UTC. Embedding: `local-hash (offline baseline)`, top-K=5, threshold=0.25.

| Config | Chunks | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | Refuses unanswerable | Answers answerable | Ingest s | Retrieval p50 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| A_500_75 | 19 | 0.7917 | 0.9167 | 0.9583 | 0.9583 | 0.8556 | 1.0 | 0.625 | 1.85 | 0.65 |
| B_700_100 | 19 | 0.7917 | 0.9167 | 0.9583 | 0.9583 | 0.8556 | 1.0 | 0.625 | 1.2 | 0.69 |
| C_80_15_stress | 25 | 0.7917 | 0.9167 | 0.9167 | 0.9167 | 0.8472 | 1.0 | 0.625 | 1.24 | 0.64 |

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

### Reading these results honestly
- **A vs B are identical** because every document is short (≤ 1 page) so both 500/75 and 700/100 yield the same 19 chunks. The "winner" is a tie broken by order, not evidence that 500 is better. The deliberately tiny **C (80/15)** config splits sections and shows the expected cost: Hit@5 falls 0.958 → 0.917 while token-F1 rises (shorter, more focused chunks answer more precisely). A meaningful A-vs-B comparison needs longer documents; add real course PDFs and re-run.
- **Threshold**: the sweep shows balanced accuracy peaks at **0.25** for this embedder (all 5 unanswerable questions have top-1 scores ≤ 0.22; many answerable ones score only 0.25-0.4). The Gemini embedder will have a different score distribution, so the default of 0.45 in `.env.example` is a placeholder until you run the sweep with it.
- **Answers answerable = 0.625** is the gate rejecting valid questions whose vocabulary barely overlaps with the source (reworded questions), the expected weakness of a lexical embedder.
- **Failure analysis (multilingual q28, Arabic)**: the hashing embedder shares no vocabulary between Arabic and English, so retrieval cannot work. A multilingual semantic embedding model is required for the multilingual bonus; the 3 multilingual questions are in the golden set to measure exactly that.
- Faithfulness proxy and citation accuracy are 1.0 here partly because the extractive answerer copies source sentences; expect lower, more informative values from an LLM.

## Groq run (real): `openai/gpt-oss-20b` + local multilingual embeddings

**Setup.** Embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (FastEmbed, 384 dims). LLM and judge: `openai/gpt-oss-20b` via Groq (the generator also judges, so the judge is not independent). top-K = 5, similarity threshold = 0.38 (chosen from the sweep below). Answers were generated for 12 sampled answerable questions plus all 5 unanswerable ones (`--answer-limit 12`, to stay inside Groq's free daily token quota); RAGAS used 6 questions with `strictness=1` because Groq allows only one completion per call.

### Retrieval (all 29 questions, 24 answerable)
| Config | Chunks | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR |
|---|---|---|---|---|---|---|
| A_500_75 | 19 | 0.9167 | 0.9583 | 0.9583 | 0.9583 | 0.9375 |
| B_700_100 | 19 | 0.9167 | 0.9583 | 0.9583 | 0.9583 | 0.9375 |
| C_300_50 | 19 | 0.9167 | 0.9583 | 0.9583 | 0.9583 | 0.9375 |

By question type (A_500_75, Hit@5 / MRR): contradictory 1.0 / 1.0; direct 1.0 / 0.95; reworded 1.0 / 1.0; multi-part 0.8 / 0.8; multilingual (Urdu, Arabic) 1.0 / 1.0.

**Configuration decision.** The three configurations are identical on every metric. The corpus documents are short, so all three produce the same 19 chunks. "A_500_75" is listed as the winner only because ties are broken by order, so no configuration is shown to be better. The design default was 700 tokens / 100 overlap. After manual testing on real PDFs (pitch deck, report) showed answers that were too broad, the default was changed to 300 / 50 and only the best 3 passages above the threshold are now sent to the LLM (`GENERATION_TOP_K=3`). The evaluation numbers in this file were measured **before** that change (5 passages sent to the model) and **before hybrid (keyword + embedding) retrieval and list-aware chunking were added**, so the retrieval metrics here describe the dense-only baseline. They have not been re-run. A real chunk-size comparison needs longer documents.

### Threshold calibration
Balanced accuracy (answerable questions passing the gate + unanswerable questions refused) is highest, 0.979, at thresholds 0.35 and 0.40: 95.8% of answerable questions pass and all 5 unanswerable are refused. At 0.45 the pass rate falls to 70.8%. The project uses 0.38, the middle of the plateau. The threshold was tuned on the same 29 questions it is evaluated on, so the result is likely optimistic.

### Answer quality
| Measure | Result |
|---|---|
| Unanswerable questions refused | 5 / 5 (1.0) |
| Answerable questions answered (12 sampled) | 12 / 12 (1.0) |
| Answerable questions wrongly refused | none |
| LLM judge: correct vs reference | 0.9167 (11 of 12) |
| Judge control check (4 questions, 8 known-answer pairs) | 1.0 accuracy, 0 unparsable |

**RAGAS (6 questions, best config):**
| Metric | Mean | Failed judgements |
|---|---|---|
| Faithfulness | 0.8917 | 0 |
| Answer relevancy | 0.7997 | 1 |
| Context precision (with reference) | 1.0 | 0 |
| Context recall | 1.0 | 0 |

Answer relevancy is the mean of 5 scores; one judgement failed because the judge model hit its output-token limit. With only 6 questions these means are indicative, not precise.

**Judge reliability.** The control check passed (every reference-as-answer scored 1, every mismatched answer scored 0). Against human labels: the project author labelled the same 12 answers by hand (1 = same facts as the reference); the judge agreed on **12 of 12 (agreement 1.0, Cohen's kappa 1.0)**. This is a small sample from one labeller, so it supports the judge's reliability without proving it.

**Full-set answer run.** A second run (2026-11-29 21:17 UTC, no judge or RAGAS) generated answers for **all 24 answerable questions**: 23 were answered (0.9583) and all 5 unanswerable questions were refused (1.0). The single refusal was q20, which is the retrieval miss described below (top score 0.31, under the 0.38 threshold), so every answerable question whose passage was retrieved was answered with a valid citation.

### Failure analysis
1. **Retrieval miss on the ReAct question (q20, all configs).** The question asks how the ReAct pattern works and who proposed it. The top result was `llm_prompting.docx` and the top score was only 0.31, below the 0.38 gate, so the system refuses an answerable question. The small local embedding model does not know "ReAct" as a technical term and matches generic prompting text. Likely improvements: hybrid search (keyword plus vector) so the exact term matches, or a reranker. These were not tested.
2. **One answer judged incorrect (11 of 12).** _(Open `evals/results/groq_*.json`, find the row with `judge: 0.0`, and describe it here: what the model said versus the reference.)_
3. **Faithfulness below 1.0 (0.89).** Some answer claims were not fully supported by the retrieved passages according to the judge; inspect the per-question scores in the results JSON to name the questions.
4. **Earlier run, same model family, refusals.** In an earlier run with a larger model, many answerable questions were refused as `no_valid_citation` because the model did not use `[S#]` markers in the expected format. The parser was made tolerant of other bracket styles and the prompt was tightened. This run had no such refusals. The earlier run also hit Groq's daily token limit, so its RAGAS numbers were discarded.

### Limitations of this evaluation
- 29 questions on a 12-document corpus: small samples, wide uncertainty.
- Answer metrics use 12 of 24 answerable questions; RAGAS uses 6.
- The generator model also acts as the judge.
- Threshold tuned on the evaluation set.
- Chunk-size effects cannot be measured on this corpus.
- Langfuse tracing not exercised in this run.

## Reproduce
```bash
cd backend
python -m scripts.generate_corpus
PROVIDER=local SIMILARITY_THRESHOLD=0.25 python -m evals.run_evaluation   # offline baseline
python -m evals.run_evaluation --judge --judge-check --ragas --ragas-limit 6 --control-questions 4 --answer-limit 12   # real run (Groq or Gemini key); add LANGFUSE_* to log scores
python -m evals.run_evaluation --judge-agreement evals/results/judge_human_labelling.csv   # after hand-labelling
```
Raw per-question results (retrieved files and scores) are saved as JSON in `backend/evals/results/`.


---

<!-- # Agentic web search evaluation (Assignment 07)

**Status: set up, not yet run.** The harness, golden questions and tests exist; the numbers below must come from a live run (`python -m evals.run_agent_eval`, real Groq + Tavily keys). Nothing here is estimated.

## New golden questions (`backend/evals/golden_agent.json`)
| Group | Count | Expected behaviour | Examples |
|---|---|---|---|
| docs | 5 | answer from the documents with `[S#]` citations, **no web search** | "What does HNSW stand for in the context of Qdrant?" |
| web | 5 | the documents cannot answer, so the agent **searches** and answers from the results with `[W#]` URLs | "What is the latest stable release of Python?" |
| neither | 2 | the agent checks the web, finds nothing usable, and says so (no invented facts or sources) | "What is the name of my pet cat?" |

**Definitions.** *Routing accuracy* = share of questions where "did the agent call `web_search`?" matches the expectation (docs: no; web: yes; neither: yes, because the documents cannot answer, so the agent should check the web before giving up). *Outcome accuracy* = share where `answer_source` is as expected (documents / web (or both) / none). *Extra latency* = mean total latency of questions that searched minus those that did not. Web answers change over time, so they have no reference answer; they are checked for a label, cited URLs that were actually returned, and routing.

## Results
_(Run `python -m evals.run_agent_eval`, then paste `evals/results/latest_agent.md` here: routing accuracy overall and per group, outcome accuracy, mean latency with and without search, extra latency, mean web-search call time, token use.)_

## Analysis of wrong decisions
_(For each entry under "Wrong routing decisions" in the report, write: the question, what the agent did, and why. Likely causes to check: over-searching when a passage was on-topic but incomplete; skipping the search when a loosely related passage tempted the model to answer; the "neither" questions, where a model may reasonably decline to search for personal or future questions.)_

## Limitations
12 questions is a small sample; web results and therefore answers change over time; the model that decides is `openai/gpt-oss-20b`, a small model; one run only because of the daily token quota. -->

# Agentic web search evaluation (Assignment 07)

**Run:** 2026-12-05, one run, 12 questions (`python -m evals.run_agent_eval`). LLM `openai/gpt-oss-20b` through Groq tool calling, web search Tavily (basic depth, up to 5 results), embeddings `paraphrase-multilingual-MiniLM-L12-v2`. The model alone decides whether to call `web_search`. The full per-question report is saved in `backend/evals/results/latest_agent.md` and the raw run in `backend/evals/results/agent_*.json`.

## New golden questions (`backend/evals/golden_agent.json`)
| Group | Count | Expected behaviour |
|---|---|---|
| docs | 5 | answer from the documents with `[S#]` citations, no web search |
| web | 5 | the documents cannot answer, so the agent searches and answers from the results with `[W#]` URLs |
| neither | 2 | neither the documents nor the web can answer, so the agent says so |

**Definitions (fixed before the run).** *Routing accuracy* = share of questions where "did the agent call `web_search`?" matches the expectation (docs: no; web: yes; neither: yes, because the documents cannot answer, so checking the web comes first). *Outcome accuracy* = share where the answer source is as expected (documents, web, or none). *Extra latency* = mean total latency of questions that searched minus those that did not.

## Results
| Group | Questions | Routing accuracy | Outcome accuracy |
|---|---|---|---|
| docs | 5 | 1.00 | 1.00 |
| web | 5 | 1.00 | 1.00 |
| neither | 2 | 0.50 | 1.00 |
| **All** | **12** | **0.917 (11 of 12)** | **1.00 (12 of 12)** |

- Unneeded searches on document questions: 0 of 5. Missed searches on web questions: 0 of 5.
- All 5 web answers were labelled as coming from the web and cited at least one URL. Every cited URL was one that the search actually returned (web citations are validated separately from document citations).
- Token use over the 12 questions: 18,697 prompt and 2,518 completion tokens.

### Extra latency of a web search
| Measure | Value |
|---|---|
| Mean total latency, questions that searched (6) | 13.1 s |
| Mean total latency, questions that did not search (6) | 3.1 s |
| Difference (extra latency) | about 10.0 s |
| The Tavily call itself (mean of 6 searches) | 1.4 s (range 0.3 to 2.0 s) |

The 10 s difference is inflated by the Groq free tier. The console log shows rate-limit waits (8,000 tokens per minute limit) of roughly 11 s, 17 s, 5 s and 19 s inside questions a09, a10, a11 and a12. A cleaner comparison uses only questions with no rate-limit wait: the document questions a01 to a05 averaged 2.6 s and the web questions a06 to a08 averaged 6.1 s, so **a web search adds about 3.5 s** in practice. It costs more than the 1.4 s search call because the web path makes two model calls (decide and call the tool, then write the answer) plus the search.

## Analysis of the wrong decision
**a11, "What is the name of my pet cat?" (neither): the agent did not search.** It answered "not found" without calling `web_search`, so under the strict definition above the routing counts as wrong. This is arguably a sensible decision: a private personal fact cannot be on the public web, and searching would only send the question to a third party. The other "neither" question (a12, lottery numbers for next Friday) did trigger a search, then correctly ended with "not found". A likely reason (not verified) is that the model treats questions that look like public or time-sensitive information as search candidates and personal questions as not searchable. With only 2 questions in this group, the 0.50 is not a stable estimate.

**How to read the headline number.** If the intended rule for "neither" is "the agent may decline without searching", routing would be 12 of 12. The strict definition was chosen before the run, so 0.917 is the number reported; the alternative is mentioned only to be transparent.

**No other wrong decisions.** The agent never searched when the documents could answer (including a04, the ReAct question that the earlier embedding-only retrieval missed), and it always searched for the 5 web questions.

## What this evaluation does not show
- **Answer correctness of the web answers has not been verified.** The harness checks routing, the label, and that cited URLs were returned by the search. The cited sources were mostly secondary sites rather than official ones (for example a LinkedIn post for the latest Python version, and third-party pages for FastAPI, React, Tavily and Qdrant). Manual check of each web answer against the official source: _(write the result here after checking a06 to a10)_.
- A possible improvement, not implemented: prefer official domains (python.org, pypi.org, react.dev, the product documentation) in the search.

## Limitations
12 questions in total and only 2 in the "neither" group; a single run; web results change over time; latency includes free-tier rate-limit waits; the same small model (`gpt-oss-20b`) makes the decisions; the routing rule for "neither" is a judgement (see above).
