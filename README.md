# Production RAG Service

Upload PDF/DOCX (plus TXT/MD) files, ask questions in natural language, and get **cited answers**, or a clear refusal when the documents do not contain the answer. Every answer shows the retrieved chunks, their count and their similarity scores.

**Stack:** FastAPI · LangGraph (QA workflow) · React + Vite + Tailwind · Qdrant · Groq or Gemini (LLM) + FastEmbed or Gemini (embeddings) · SQLite · pytest · RAGAS + LLM-as-judge + Langfuse for evaluation/tracing.
**Public URL:** _add your deployment URL here after deploying (see Deployment)._

## Quick start (offline, no API key)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # then set PROVIDER=local and SIMILARITY_THRESHOLD=0.25
uvicorn app.main:app --reload   # API + Swagger: http://127.0.0.1:8000/docs
```
`PROVIDER=local` uses a deterministic hashing embedder and an extractive answerer so everything runs without network access. It is **not semantic**; use it for tests and demos of the pipeline only.

## Real setup with Groq (LLM) + local embeddings
Groq serves chat models only (no embeddings), so retrieval uses a small local multilingual model (FastEmbed, runs on CPU, no key or quota).
1. Create a key at console.groq.com and put it in `backend/.env`: `PROVIDER=groq` and `GROQ_API_KEY=...`.
2. Check `GROQ_LLM_MODEL` is currently available (https://console.groq.com/docs/models). The first run downloads the embedding model (~220 MB) once.
3. Run `python -m evals.run_evaluation --no-answers`, read the threshold table in `evals/results/latest_groq.md` and set `SIMILARITY_THRESHOLD`.
4. If you hit Groq's rate limits set `LLM_REQUESTS_PER_MINUTE=20` (the evaluation does this automatically).
Changing the embedding model later needs a fresh `backend/storage` folder and re-uploading documents (the app tells you if dimensions differ).

## Alternative setup (Gemini)
1. Create an API key in Google AI Studio and put it in `backend/.env` (`GEMINI_API_KEY=...`). Never commit `.env`.
2. **Verify the model IDs** in `.env` against Google's current model list (`GEMINI_EMBEDDING_MODEL`, `GEMINI_LLM_MODEL`), plus pricing, rate limits and data-handling terms.
3. Run the API as above with `PROVIDER=gemini`.

## Langfuse tracing (optional)
Create a Langfuse project, then set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` (and `LANGFUSE_HOST` for self-hosted/EU) in `.env`. Every question is traced node by node, the Gemini call is recorded with token usage, and evaluation runs push per-question scores. Without keys, tracing is a no-op.

## Frontend
```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (proxies /api to :8000)
npm run build      # produces frontend/dist, which FastAPI then serves at "/"
```

## Corpus, tests, evaluation, notebooks
```bash
cd backend
python -m scripts.generate_corpus          # (re)creates the 12-document sample corpus in evals/corpus
PROVIDER=local python -m pytest -v          # 64 tests
python -m evals.run_evaluation              # full evaluation with the configured provider
PROVIDER=local SIMILARITY_THRESHOLD=0.25 python -m evals.run_evaluation --no-answers   # retrieval only
python -m evals.run_evaluation --judge --judge-check --ragas   # LLM-as-judge, judge reliability check, RAGAS (needs Gemini key)
python -m evals.run_evaluation --judge-agreement evals/results/judge_human_labelling.csv   # judge vs your own labels
python -m scripts.make_notebooks            # regenerate notebooks/ (already executed copies are committed)
```
Results land in `backend/evals/results/` (`latest_<provider>.md` + full JSON). See `EVAL.md`.

## API summary (full docs at `/docs`)
| Method | Endpoint | Purpose | Success |
|---|---|---|---|
| POST | `/api/auth/signup`, `/api/auth/login` | Account + JWT (login is an OAuth2 form; username = email) | 201 / 200 |
| POST | `/api/documents/upload` | Upload + ingest | 201 |
| GET | `/api/documents`, `/api/documents/{id}` | List / details | 200 |
| DELETE | `/api/documents/{id}` | Delete document **and its vectors** | 204 |
| POST | `/api/chat/ask` | Cited answer + retrieved chunks with scores | 200 |
| GET | `/api/health`, `/api/metrics` | Health; p50/p95 latency, error rate, tokens, cost | 200 |

Errors always use `{"error": {"code", "message", "request_id"}}` with 400/401/404/409/413/415/422/429/503.

## Deployment
`Dockerfile` builds the React app and serves it from FastAPI (single service). `docker compose up --build` adds a Qdrant container. `render.yaml` is a ready blueprint for Render (set `GEMINI_API_KEY` in the dashboard). Put the URL at the top of this README.

## Project layout
```
backend/app/        config, schemas, auth, database, ingestion/, retrieval, generation, guardrails, services, api/, main
backend/evals/      golden_dataset.json, metrics.py, run_evaluation.py, configs.json, corpus/, results/
backend/tests/      unit + API tests          backend/notebooks/  6 pipeline notebooks
frontend/           React + Vite + Tailwind   DESIGN.md · EVAL.md · AI_USAGE.md
```

## Agentic web search (Assignment 07, branch `feature/web-search-agent`)
The service can answer from the web when your documents are not enough, and **the LLM decides** whether to search, through tool calling (Groq function calling with a `web_search` tool backed by Tavily). No threshold, keyword list or `if` statement makes that decision.

| Situation | What happens |
|---|---|
| Documents can answer | Answer with `[S1]` document citations; no web search |
| Documents cannot answer | The model calls `web_search`; the answer is labelled **"From the web (not from your documents)"** and cites `[W1]` URLs |
| Neither can answer | "I could not find this in your documents or on the web." |

**Setup:** create a free key at tavily.com and add `TAVILY_API_KEY=tvly-...` to `backend/.env` (with `PROVIDER=groq`). Without the key the tool is not offered and the app behaves exactly as before.

**API:** `POST /api/chat/ask` now also returns `answer_source` (`documents` | `web` | `both` | `none`), `tools_used`, `web_sources` (title, URL, snippet, `cited`), `web_search_ms` and `web_results_filtered`. Document `citations` and `web_sources` are always separate. The frontend shows a source badge, the tool trace and a **Web sources** panel next to the retrieved passages.

**Safety:** web results are untrusted data. HTML is stripped, only `http(s)` URLs are kept, and any result containing instruction-like text (prompt injection) is dropped before the model sees it. At most one search is allowed per question.

**Evaluate:** `python -m evals.run_agent_eval` runs the 12 new questions (5 documents-only, 5 web, 2 neither) and reports routing accuracy and the extra latency of a web search (see `EVAL.md`). One run uses about two model calls per web question, so mind Groq's daily token limit.
