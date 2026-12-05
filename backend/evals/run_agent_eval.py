"""Evaluation of the agentic web search (Assignment 07): ``python -m evals.run_agent_eval``.

Runs 12 questions through the real agent (real LLM + real Tavily search):
  5 the documents can answer  -> the agent must NOT search the web,
  5 that need the web         -> the agent must search,
  2 that neither can answer   -> the agent should check the web, then say so.
Reports routing accuracy, outcome accuracy and the extra latency a web search adds.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.agent import build_agent_graph
from app.config import Settings
from app.database import Database, utc_now
from app.generation import build_llm
from app.ingestion.embeddings import build_embedder
from app.retrieval import Retriever
from app.web_search import build_web_search
from evals.run_evaluation import USER, build_index, save_text

ROOT = Path(__file__).parent
ACCEPTED = {"documents": {"documents"}, "web": {"web", "both"}, "none": {"none"}}


def summarize(rows: list[dict]) -> dict:
    """Pure function: routing accuracy, outcome accuracy, latency and the wrong decisions."""
    def mean(v):
        return round(sum(v) / len(v), 4) if v else None

    routing = [r["searched"] == r["expected_search"] for r in rows]
    outcome = [r["answer_source"] in ACCEPTED[r["expected_outcome"]] for r in rows]
    searched = [r["total_ms"] for r in rows if r["searched"]]
    plain = [r["total_ms"] for r in rows if not r["searched"]]
    by_group = {g: {"n": sum(r["group"] == g for r in rows),
                    "routing_accuracy": mean([x for x, r in zip(routing, rows) if r["group"] == g]),
                    "outcome_accuracy": mean([x for x, r in zip(outcome, rows) if r["group"] == g])}
                for g in sorted({r["group"] for r in rows})}
    web_answers = [r for r in rows if r["answer_source"] in ("web", "both")]
    return {
        "questions": len(rows),
        "routing_accuracy": mean(routing),
        "outcome_accuracy": mean(outcome),
        "by_group": by_group,
        "unneeded_searches_on_docs_questions": sum(r["searched"] for r in rows if r["group"] == "docs"),
        "missed_searches_on_web_questions": sum(not r["searched"] for r in rows if r["group"] == "web"),
        "mean_latency_ms_with_search": mean(searched),
        "mean_latency_ms_without_search": mean(plain),
        "extra_latency_ms": round(mean(searched) - mean(plain), 1) if searched and plain else None,
        "mean_web_search_ms": mean([r["web_ms"] for r in rows if r["web_ms"] is not None]),
        "web_answers_with_cited_url": f"{sum(bool(r['cited_urls']) for r in web_answers)}/{len(web_answers)}",
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "wrong_decisions": [{"id": r["id"], "group": r["group"], "question": r["question"], "searched": r["searched"],
                             "expected_search": r["expected_search"], "answer_source": r["answer_source"]}
                            for r, ok in zip(rows, routing) if not ok],
    }


def render_markdown(settings: Settings, summary: dict, rows: list[dict]) -> str:
    s = summary
    lines = [f"# Agentic web search evaluation ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)", "",
             f"LLM `{settings.groq_llm_model}` (Groq tool calling), web search `Tavily`, embeddings `{settings.fastembed_model}`, "
             f"top-K={settings.top_k}, passages shown to the model={settings.generation_top_k}.", "",
             f"**Routing accuracy: {s['routing_accuracy']}** ({s['questions']} questions) · outcome accuracy: {s['outcome_accuracy']}", "",
             "| Group | Questions | Routing accuracy | Outcome accuracy |", "|---|---|---|---|"]
    lines += [f"| {g} | {d['n']} | {d['routing_accuracy']} | {d['outcome_accuracy']} |" for g, d in s["by_group"].items()]
    lines += ["", f"- Unneeded searches on document questions: {s['unneeded_searches_on_docs_questions']}",
              f"- Missed searches on web questions: {s['missed_searches_on_web_questions']}",
              f"- Mean latency with web search: {s['mean_latency_ms_with_search']} ms; without: {s['mean_latency_ms_without_search']} ms; "
              f"**extra latency: {s['extra_latency_ms']} ms** (web search call itself: {s['mean_web_search_ms']} ms)",
              f"- Web answers that cite at least one URL: {s['web_answers_with_cited_url']}",
              f"- Tokens: {s['prompt_tokens']} prompt / {s['completion_tokens']} completion", "",
              "| id | group | expected search | searched | outcome | total ms | web ms | cited URLs |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['group']} | {r['expected_search']} | {r['searched']} | {r['answer_source']} | {r['total_ms']} | "
              f"{r['web_ms'] if r['web_ms'] is not None else '-'} | {', '.join(r['cited_urls']) or '-'} |" for r in rows]
    lines += ["", "## Wrong routing decisions", ""]
    lines += [f"- `{w['id']}` ({w['group']}): searched={w['searched']}, expected={w['expected_search']}, outcome={w['answer_source']}: {w['question']}"
              for w in s["wrong_decisions"]] or ["- none"]
    return "\n".join(lines) + "\n"


async def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--golden", default=str(ROOT / "golden_agent.json"))
    ap.add_argument("--corpus", default=str(ROOT / "corpus"))
    args = ap.parse_args()

    settings = Settings()
    if not settings.agent_active:
        raise SystemExit("The agent is not active: set PROVIDER=groq, GROQ_API_KEY and TAVILY_API_KEY in backend/.env.")
    settings = settings.model_copy(update={"llm_requests_per_minute": settings.llm_requests_per_minute or 20,
                                           "rate_limit_patience_seconds": max(settings.rate_limit_patience_seconds, 90.0)})
    embedder, llm = build_embedder(settings), build_llm(settings)
    store, n_chunks, _ = await build_index(settings, embedder, settings.chunk_size_tokens, settings.chunk_overlap_tokens, Path(args.corpus))
    db = Database(":memory:")
    for f in sorted(Path(args.corpus).iterdir()):  # register the corpus as this user's ready documents
        db.add_document({"document_id": f.stem, "user_id": USER, "file_name": f.name, "file_hash": f.stem, "file_type": f.suffix[1:],
                         "file_size": f.stat().st_size, "storage_path": str(f), "upload_date": utc_now(), "status": "ready",
                         "chunk_count": 1, "page_count": None, "warnings": "", "error": None})
    graph = build_agent_graph(settings, db, Retriever(settings, embedder, store), llm, build_web_search(settings))

    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    rows = []
    for q in golden:
        t0 = time.perf_counter()
        st = await graph.ainvoke({"user_id": USER, "question": q["question"], "document_ids": None})
        total = int((time.perf_counter() - t0) * 1000)
        cited = set(st.get("cited_web", []))
        rows.append({"id": q["id"], "group": q["group"], "question": q["question"], "expected_search": q["expected_search"],
                     "expected_outcome": q["expected_outcome"], "tools_used": st.get("tools_used", []),
                     "searched": "web_search" in st.get("tools_used", []), "answer_source": st["answer_source"],
                     "refused": st["refused"], "refusal_reason": st["refusal_reason"], "answer": st["answer_text"],
                     "total_ms": total, "web_ms": st.get("web_ms") if st.get("web_done") else None,
                     "web_query": st.get("web_query"), "web_filtered": st.get("web_filtered", 0),
                     "cited_urls": [r.url for r in st.get("web_results", []) if r.source_id in cited],
                     "returned_urls": [r.url for r in st.get("web_results", [])],
                     "prompt_tokens": st.get("prompt_tokens", 0), "completion_tokens": st.get("completion_tokens", 0)})
        print(f"{q['id']} [{q['group']}] searched={rows[-1]['searched']} -> {rows[-1]['answer_source']} ({total} ms)", flush=True)

    summary = summarize(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    save_text(out / f"agent_{stamp}.json", json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False))
    md = render_markdown(settings, summary, rows)
    save_text(out / "latest_agent.md", md)
    print("\n" + md)


if __name__ == "__main__":
    asyncio.run(main())
