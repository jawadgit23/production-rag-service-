# DESIGN.md: architecture and decisions

## Framework choice (code-based, no auto-builders)
The service is plain code plus two frameworks: **LangGraph** orchestrates the question-answering workflow and **LangChain** components provide the Gemini chat/embedding wrappers used by RAGAS. No Flowise/Langflow/Dify or other drag-and-drop builders are used.
- *Why LangGraph for QA:* the flow has real branches (no documents → refuse; score below threshold → refuse without calling the LLM; otherwise generate). A `StateGraph` makes those branches explicit and testable (`tests/test_frameworks.py` asserts the graph's nodes and that refusal branches never reach the LLM), and each node becomes a Langfuse span for free.
- *Why not LangChain chains/retrievers for everything:* ingestion, Qdrant filtering, citation validation and guardrails need precise control and auditing, so they stay in our own modules behind interfaces. Trade-off: slightly more code than a stock `RetrievalQA`, in exchange for control over refusal, citations and access checks.
- *Why RAGAS/Langfuse/LLM-judge:* see EVAL.md.

## Architecture
Two independent workflows. The LLM never searches the database; Qdrant does.

```
Ingestion : Upload → validate (ext, magic bytes, size, hash) → dedupe → extract → clean → chunk → embed → Qdrant + SQLite(ready)
Question  : LangGraph: validate_and_scope → retrieve → [threshold gate] → generate → answer + chunks + scores
            (validate = guardrails + ownership; retrieve = embed query + Qdrant top-K with owner filter;
             generate = grounded prompt → LLM → refusal/citation/leak validation; refusal branches skip the LLM)
```
Layers: `api/` (thin routes) → `document_service` / `qa_service` (business logic) → `ingestion/`, `retrieval`, `generation`, `guardrails`. Providers sit behind `EmbeddingProvider` / `LLMProvider` interfaces so models can be swapped. A `Container` wires everything once at startup (also used to inject fakes in tests).

## Decisions (what · why · rejected · trade-off)
| Area | Chosen | Why | Rejected | Trade-off |
|---|---|---|---|---|
| Corpus | 12 AI/Python docs, 7 PDF + 5 DOCX, includes a table and a deliberately conflicting pair | Small enough to label by hand, large enough for retrieval confusion (similar topics across files); covers direct, reworded, multi-part, unanswerable, contradictory, multilingual questions | One document (no retrieval variety); a huge corpus (unverifiable labels) | Short documents mean chunk-size effects are weak; see EVAL.md |
| Extraction | PyMuPDF (+ `find_tables`), python-docx in document order, TXT/MD | Fast, page numbers preserved; tables become `Header: value` lines; repeated headers/footers removed | OCR-first, hosted parsers | Scanned PDFs are rejected with 400 (OCR is future work); complex layouts may degrade |
| Chunking | Structure-aware recursive: section → paragraph → sentence → words; 300 tokens / 50 overlap default (changed from 700/100 after real-document testing showed whole-page passages gave broad answers); sections are hard boundaries; roadmap-style lists ("Week 1 ... Week 2 ...", Day/Step/Chapter/Module N) are split into one chunk per item | Keeps ideas together and gives citations a precise location | Fixed-size splitting (cuts sentences) | Token count is an estimate (words+punctuation) so no tokenizer download is needed; applied identically to every config |
| Embeddings | Selectable behind an interface. With Groq: local FastEmbed `paraphrase-multilingual-MiniLM-L12-v2` (384 dims, ONNX, CPU). Alternative: Gemini embeddings (768 dims, task types) | Groq has no embedding API; a local model needs no key/quota, keeps document text on the machine and handles Urdu/Arabic | OpenAI embeddings; English-only MiniLM | Weaker than large hosted models on hard queries; ~220 MB download; changing model needs re-embedding (dimension mismatch is detected) |
| Vector DB | Qdrant, cosine, payload = ids, filename, page/section, chunk index, text; owner/document filters | Persistent, metadata filtering, local embedded mode for dev and a server for prod; HNSW scales to millions | FAISS (no metadata/persistence layer), Chroma, Pinecone (extra hosted dependency) | Embedded mode is single-process |
| Retrieval | **Hybrid**: dense Qdrant search + in-process BM25 keyword search fused with Reciprocal Rank Fusion; a passage is relevant if its cosine score clears the threshold OR it contains most of the question's keywords (and every number in it). Top-K=5 retrieved and shown; only the best 3 passages above the similarity threshold are sent to the LLM (focused answers, fewer tokens); threshold calibrated on the golden set | Simple baseline first; scores are exposed to the user | Dense-only (missed exact terms such as "Week 1" vs "Week 11" and "ReAct" in testing); reranking (not added) | BM25 runs over all chunks in the user's scope in memory (fine for thousands of chunks; use Qdrant sparse vectors for larger corpora) |
| LLM | Groq-hosted Llama (default `llama-3.3-70b-versatile`) via its OpenAI-compatible API, temperature 0; Gemini Flash selectable | Very low latency, generous free tier, strong open model | Larger/closed models (slower/costlier), local small models (hardware) | Provider sees document excerpts; free-tier rate limits (throttle + 429 wait implemented) |
| Prompt | Delimited `<sources>`, "untrusted data" rule, citation ids `[S1]`, exact refusal token, conflict rule, answer in question's language | Grounding, traceability, multilingual | Free-form prompts | Prompting reduces but cannot guarantee compliance, hence backend validation |
| App DB | SQLite (users, documents, hashes, status), unique `(user_id, file_hash)` | Zero-ops; unique constraint makes dedupe race-safe | Postgres from day one | Swap to Postgres for multi-instance deployment |
| Auth | Signup/login, scrypt password hashes, JWT (HS256), per-user isolation | Required for ownership; stdlib hashing avoids native deps | Sessions | Rotate `JWT_SECRET` via env |
| Frontend | React + Vite + Tailwind | Bonus requirement; interactive evidence panel | Plain HTML/CSS | Build step |

## Citation integrity
The backend, not the model, is the authority for filename/page/chunk id. The model may only emit `[S#]` ids. `validate_citations` keeps ids that map to chunks retrieved for this request and strips others. An answer with no valid citation is converted to a refusal. Answers that match prompt/secret leak patterns are replaced.

## Guardrails
| Layer | Controls |
|---|---|
| Input | empty / too-long (422), prompt-injection and jailbreak patterns (400, English + some Arabic/Urdu), rate limit (429), no-documents case, off-topic handled by the retrieval threshold + model refusal |
| Document | type/magic-byte/size/corruption checks; hidden instruction-like text is flagged (warning in UI, log) and only ever sent inside delimited `<sources>` as data |
| Retrieval | owner filter applied server-side in Qdrant on every query; selected IDs verified against the user's records |
| Output | citation validation, refusal on insufficient evidence, system-prompt and key-pattern leak detection |
Limits: pattern lists are not exhaustive and evolve; defence in depth (delimiting, access control, output validation) is the real protection.

## Reliability
Every external call (embeddings, LLM, Qdrant) has a timeout; embeddings and LLM have bounded retries with backoff and map failures to 503. Embedding batches run concurrently under a semaphore. Failed ingestion rolls back vectors, file and row. Delete verifies zero remaining vectors before reporting 204 and otherwise leaves a retryable `deleting` status. Each request gets an id, latency log and metrics (no bodies or secrets logged).

## Testing approach
Notebooks first (pipeline steps), then 64 pytest tests: unit (extraction, chunking, citation validation, guardrails, metrics) and API tests via `TestClient` (success paths and expected 400/401/404/409/413/415/422/429/503, delete-then-not-retrievable, user isolation, concurrency). Tests run against the offline provider with in-memory Qdrant/SQLite so they are fast and deterministic; fault injection replaces provider methods to prove 503 handling.

## Known limitations
OCR not implemented; similarity scores are not confidence; no hybrid search/reranking yet; in-memory rate limiter and metrics are single-process; RAGAS and Langfuse are integrated but have only been smoke-tested with stand-in models; real runs need your keys. The built-in `/api/metrics` provides p50/p95, error rate, tokens and cost without Langfuse.

## Web search tool choice and why the LLM decides (Assignment 07)
**Tool: Tavily Search API.** A plain HTTPS call that returns `title`, `url` and `content` per result, with a free tier. We call it ourselves as a *function tool*, so we control exactly what the model sees and what the UI shows.
- *Rejected: Groq's built-in `browser_search`.* It works with `gpt-oss` models and needs no extra key, but it runs on Groq's side: we could not filter injected instructions out of pages before the model reads them, and the shape of the returned URLs (needed for a separate, clickable web-source list) was not something we could verify or control.
- *Rejected: scraping a search engine page.* Fragile and may violate terms of service.
- *Trade-offs:* an extra API key and credit quota; added latency (measured in EVAL.md); the search query leaves the system, so it is capped at 200 characters and the prompt asks for a short, focused query.

**Why the LLM decides, not a rule.** Whether the documents are "enough" is a reading-comprehension judgement: a passage can be on-topic and similar (high score) yet not contain the answer, or contain the answer with a low embedding score (as with "Week 1" vs "Week 11"). A similarity threshold, keyword list or `if` cannot tell those apart, and the assignment forbids them. So the model receives the question, the top passages from the user's documents (always shown, scores only as a rough hint) and one tool, `web_search`. It either answers from the passages or calls the tool.

**What is fixed by code (and why it is not the decision).** Document retrieval always runs first; at most one web search is allowed per question (the tool is withdrawn after use, which bounds cost and latency); answers are validated afterwards. None of these decides *whether the web is needed*.

**Keeping sources separate.** Document citations (`[S#]`) and web citations (`[W#]`) are validated independently against what was actually retrieved/returned, live in different response fields (`citations` vs `web_sources`) and different UI panels, and a web answer is prefixed "From the web (not from your documents)". An answer with no valid citation is refused.

**Web content is data only.** Results are delimited and marked untrusted in the prompt; HTML is stripped; non-`http(s)` URLs are dropped; results containing instruction-like text are removed before the model sees them (and counted in `web_results_filtered`). Guardrails on the question itself still run first.

**Known limits.** The model can still over-search or under-search; this is measured as routing accuracy in EVAL.md. Tavily snippets are short, so detailed answers may be thin. Only the Groq provider is wired for tool calling.
