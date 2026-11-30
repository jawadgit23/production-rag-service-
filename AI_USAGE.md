# AI_USAGE.md

Transparency record required by the course AI usage policy. **Complete the bracketed parts yourself.**

## Tools and models
- Claude (Anthropic) assistant: used to generate the first version of the code structure, tests, notebooks, corpus, golden dataset and documentation from the assignment brief and the strategy plan.
- Runtime models (in the product): Gemini embedding + Gemini Flash-family LLM via the Gemini API (exact model IDs in `backend/.env.example`).

## Prompts
1. Initial prompt: shared the assignment brief (Production RAG Service) and the strategy plan PDF and asked for the complete project to be built to 100 % of the brief.
2. [Add every further prompt you send here.]

## Chat history
[Export and attach the full chat transcript as `chat_history.md` or PDF; the course requires the complete history.]

## Configuration
See `backend/.env.example`: temperature 0, top-K 5, chunk 700/100, threshold (calibrated), embedding dimensions 768.

## Understanding the code
You must be able to explain every module. Suggested walk-through order: `config.py` → `ingestion/*` → `storage.py` → `retrieval.py` → `generation.py` → `guardrails.py` → services → API → tests → `evals/`.
