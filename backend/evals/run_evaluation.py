"""One-command reproducible evaluation: ``python -m evals.run_evaluation``.

For every configuration in ``configs.json`` it ingests the corpus into a fresh
in-memory Qdrant collection, measures retrieval (Hit@K, Recall@K, MRR), sweeps
the similarity threshold, and (optionally) evaluates generated answers.
Results are written to ``evals/results/`` and summarised in ``latest.md``.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from app.generation import build_llm, generate_answer
from app.ingestion.chunking import chunk_sections
from app.ingestion.embeddings import build_embedder
from app.ingestion.extraction import extract
from app.ingestion.storage import VectorStore
from app import tracing
from app.retrieval import select_context
from evals import metrics as M
from evals.judge import (agreement_from_csv, export_for_human_labelling, judge, judge_control_accuracy)

ROOT = Path(__file__).parent
KS = (1, 3, 5)
USER = "eval-user"


async def build_index(settings: Settings, embedder, size: int, overlap: int, corpus: Path):
    """Ingest the whole corpus with the given chunking configuration."""
    s = settings.model_copy(update={"qdrant_url": None, "qdrant_path": ":memory:"})
    store = VectorStore(s, embedder.dimensions)
    n_chunks = 0
    t0 = time.perf_counter()
    for f in sorted(corpus.iterdir()):
        if f.suffix.lower() not in (".pdf", ".docx", ".txt", ".md"):
            continue
        res = extract(f, f.suffix.lower())
        chunks = chunk_sections(res.sections, size, overlap)
        vecs = await embedder.embed_documents([c.embedding_text for c in chunks])
        await store.upsert_chunks(user_id=USER, document_id=f.stem, file_name=f.name, chunks=chunks, vectors=vecs)
        n_chunks += len(chunks)
    return store, n_chunks, time.perf_counter() - t0


def threshold_sweep(rows: list[dict]) -> list[dict]:
    """For each threshold: accuracy of the answerable/unanswerable gate on top-1 scores."""
    out = []
    for i in range(10, 91, 5):
        t = i / 100
        ans = [r for r in rows if r["answerable"]]
        una = [r for r in rows if not r["answerable"]]
        tpr = sum(r["top1"] >= t for r in ans) / len(ans) if ans else 0
        tnr = sum(r["top1"] < t for r in una) / len(una) if una else 0
        out.append({"threshold": t, "answerable_pass_rate": round(tpr, 3), "unanswerable_refuse_rate": round(tnr, 3),
                    "balanced_accuracy": round((tpr + tnr) / 2, 3)})
    return out


async def evaluate_config(settings, embedder, llm, cfg, golden, corpus, answers: bool, use_judge: bool) -> dict:
    store, n_chunks, ingest_s = await build_index(settings, embedder, cfg["chunk_size"], cfg["overlap"], corpus)
    per_q, lat = [], []
    for q in golden:
        t0 = time.perf_counter()
        vec = await embedder.embed_query(q["question"])
        hits = await store.search(vec, user_id=USER, document_ids=None, top_k=max(KS))
        lat.append((time.perf_counter() - t0) * 1000)
        texts = [h.text for h in hits]
        row = {"id": q["id"], "type": q["type"], "answerable": q["answerable"], "top1": hits[0].score if hits else 0.0,
               "retrieved": [{"file": h.file_name, "score": round(h.score, 3)} for h in hits]}
        if q["answerable"]:
            for k in KS:
                row[f"hit@{k}"] = M.hit_at_k(texts, q["evidence"], k)
                row[f"recall@{k}"] = M.recall_at_k(texts, q["evidence"], k)
            row["rr"] = M.reciprocal_rank(texts, q["evidence"])
        if answers:
            passed = bool(hits) and hits[0].score >= settings.similarity_threshold
            if passed:
                ctx_hits = select_context(hits, settings.similarity_threshold, settings.generation_top_k)
                ans = await generate_answer(llm, q["question"], ctx_hits, [])
                refused, text, cites, reason = ans.refused, ans.text, ans.citations, ans.reason
                row["raw_answer"] = ans.raw[:400] if ans.refused else None
            else:
                refused, text, cites, reason = True, "", [], "below_similarity_threshold"
            row["refusal_reason"] = reason if refused else None
            row["refused"] = refused
            row["answer"], row["contexts"] = text, [h.text for h in ctx_hits]
            row["correct_behaviour"] = float(refused != q["answerable"])
            if q["answerable"] and not refused:
                by_id = {f"S{i+1}": h for i, h in enumerate(hits)}
                row["token_f1"] = M.token_f1(text, q["reference_answer"])
                ctx = " ".join(by_id[c.source_id].text for c in cites if c.source_id in by_id)
                row["faithfulness_proxy"] = M.faithfulness_proxy(text, ctx)
                row["citation_accuracy"] = float(any(M.covered_phrases(by_id[c.source_id].text, q["evidence"])
                                                     for c in cites if c.source_id in by_id))
                if use_judge:
                    row["judge"] = await judge(llm, q["question"], q["reference_answer"], text)
                row["reference"], row["question"] = q["reference_answer"], q["question"]
        per_q.append(row)

    def agg(rows, key):
        return M.mean([r[key] for r in rows if key in r and r[key] is not None])

    result = {"config": cfg, "chunks": n_chunks, "ingest_seconds": round(ingest_s, 2),
              "retrieval_latency_ms_p50": round(statistics.median(lat), 2), "per_question": per_q,
              "threshold_sweep": threshold_sweep(per_q), "overall": {}, "by_type": {}}
    groups = {"overall_answerable": [r for r in per_q if r["answerable"]]}
    for typ in sorted({r["type"] for r in per_q if r["answerable"]}):
        groups[typ] = [r for r in per_q if r["type"] == typ]
    keys = [f"hit@{k}" for k in KS] + [f"recall@{k}" for k in KS] + ["rr"]
    if answers:
        keys += ["token_f1", "faithfulness_proxy", "citation_accuracy"] + (["judge"] if use_judge else [])
    for name, rows in groups.items():
        d = {("mrr" if k == "rr" else k): agg(rows, k) for k in keys}
        (result["overall"] if name == "overall_answerable" else result["by_type"]).update({name: d} if name != "overall_answerable" else d)
    if answers:
        una = [r for r in per_q if not r["answerable"]]
        ans_rows = [r for r in per_q if r["answerable"]]
        result["overall"]["unanswerable_refusal_rate"] = agg(una, "correct_behaviour")
        result["overall"]["answerable_answered_rate"] = agg(ans_rows, "correct_behaviour")
    return result


def render_markdown(provider: str, results: list[dict], settings: Settings) -> str:
    lines = [f"# Evaluation results ({provider})", "", f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. "
             f"Embedding: `{ {'local': 'local-hash (offline baseline)', 'fastembed': settings.fastembed_model, 'gemini': settings.gemini_embedding_model}[settings.effective_embedding_provider] }`, "
             f"LLM: `{ {'local': 'extractive stand-in', 'groq': settings.groq_llm_model, 'gemini': settings.gemini_llm_model}[settings.effective_llm_provider] }`, "
             f"top-K={settings.top_k}, threshold={settings.similarity_threshold}.", "",
             "| Config | Chunks | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | Refuses unanswerable | Answers answerable | Ingest s | Retrieval p50 ms |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        o = r["overall"]
        lines.append(f"| {r['config']['name']} | {r['chunks']} | {o['hit@1']} | {o['hit@3']} | {o['hit@5']} | {o['recall@5']} | {o['mrr']} | "
                     f"{o.get('unanswerable_refusal_rate', '-')} | {o.get('answerable_answered_rate', '-')} | {r['ingest_seconds']} | {r['retrieval_latency_ms_p50']} |")
    best = max(results, key=lambda r: (r["overall"]["mrr"], r["overall"]["recall@5"]))
    lines += ["", f"**Winner by MRR then Recall@5:** `{best['config']['name']}`", "", "## By question type (best config)", "",
              "| Type | Hit@5 | Recall@5 | MRR |", "|---|---|---|---|"]
    for t, d in best["by_type"].items():
        lines.append(f"| {t} | {d['hit@5']} | {d['recall@5']} | {d['mrr']} |")
    sweep = max(best["threshold_sweep"], key=lambda s: s["balanced_accuracy"])
    lines += ["", f"## Threshold calibration ({best['config']['name']})", "",
              "| Threshold | Answerable pass | Unanswerable refused | Balanced acc. |", "|---|---|---|---|"]
    lines += [f"| {s['threshold']} | {s['answerable_pass_rate']} | {s['unanswerable_refuse_rate']} | {s['balanced_accuracy']} |"
              for s in best["threshold_sweep"]]
    lines += ["", f"Best balanced accuracy at threshold **{sweep['threshold']}**.", "", "## Retrieval failures (relevant chunk not in top 5), every config", ""]
    for r in results:
        fails = [x for x in r["per_question"] if x["answerable"] and x.get("hit@5", 1) == 0]
        lines.append(f"- `{r['config']['name']}`: " + (", ".join(f"`{x['id']}` ({x['type']}, top file `{x['retrieved'][0]['file'] if x['retrieved'] else '-'}`)" for x in fails) or "none"))
    wrongly = [x for x in best["per_question"] if x["answerable"] and x.get("refused")]
    if any("refused" in x for x in best["per_question"]):
        lines += ["", f"## Answerable questions that were refused ({best['config']['name']})", ""]
        lines += [f"- `{x['id']}` ({x['type']}): {x.get('refusal_reason')}, top score {x['top1']:.2f}"
                  + (f" | model said: {x['raw_answer']!r}" if x.get("raw_answer") else "") for x in wrongly] or ["- none"]
    return "\n".join(lines) + "\n"


def render_extras(extras: dict) -> str:
    """Markdown for judge / RAGAS sections."""
    lines = []
    if "ragas" in extras:
        r = extras["ragas"]
        lines += ["", f"## RAGAS ({r['samples']} answerable questions, best config)", "", "| Metric | Mean | Judge failures (NaN) |", "|---|---|---|"]
        lines += [f"| {k} | {v} | {r['nan_counts'][k]} |" for k, v in r["means"].items()]
    if "judge_mean" in extras:
        lines += ["", f"## LLM-as-a-judge\n\nMean correctness (1 = agrees with the reference): **{extras['judge_mean']}**"]
    if "judge_control_check" in extras:
        c = extras["judge_control_check"]
        lines += ["", f"Judge control check: {c['accuracy']} accuracy over {c['pairs']} known-answer pairs "
                      f"(positives {c['positive_accuracy']}, negatives {c['negative_accuracy']}, unparsable {c['unparsable']})."]
    if "judge_human_agreement" in extras:
        h = extras["judge_human_agreement"]
        lines += ["", f"Judge vs human: {h['agreement']} agreement, Cohen's kappa {h['cohen_kappa']} on {h['labelled']} labelled answers."]
    return "\n".join(lines) + ("\n" if lines else "")


def log_to_langfuse(best: dict, extras: dict) -> None:
    """Send one trace per evaluated question, with its retrieval metrics as Langfuse scores."""
    from langfuse import get_client, observe

    @observe(name="eval_question")
    def one(row: dict) -> None:
        client = get_client()
        client.update_current_span(input=row.get("question", row["id"]), output=row.get("answer"),
                                   metadata={"config": best["config"]["name"], "type": row["type"], "id": row["id"]})
        for key in ("hit@5", "rr", "token_f1", "faithfulness_proxy", "citation_accuracy", "judge"):
            if row.get(key) is not None:
                client.score_current_trace(name=key, value=float(row[key]))

    for row in best["per_question"]:
        one(row)
    tracing.flush()


def merge_answer_stage(retrieval_only: dict, answered: dict) -> dict:
    """Keep retrieval metrics from the FULL question set and add answer-stage results.

    With ``--answer-limit`` the answer stage runs on a subset; without this merge the
    winning config's retrieval numbers would be computed on fewer questions than the others.
    """
    by_id = {r["id"]: r for r in answered["per_question"]}
    merged = dict(retrieval_only)
    merged["per_question"] = [{**row, **by_id.get(row["id"], {})} for row in retrieval_only["per_question"]]
    retrieval_keys = [k for k in retrieval_only["overall"] if k.startswith(("hit@", "recall@")) or k == "mrr"]
    merged["overall"] = {**answered["overall"], **{k: retrieval_only["overall"][k] for k in retrieval_keys}}
    return merged


def save_text(path: Path, text: str) -> None:
    """Write UTF-8 explicitly (Windows defaults to cp1252 and fails on characters like U+2011)."""
    path.write_text(text, encoding="utf-8")


async def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # keep console printing safe on Windows too
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", default=str(ROOT / "configs.json"))
    ap.add_argument("--golden", default=str(ROOT / "golden_dataset.json"))
    ap.add_argument("--corpus", default=str(ROOT / "corpus"))
    ap.add_argument("--no-answers", action="store_true", help="retrieval metrics only (no LLM calls)")
    ap.add_argument("--judge", action="store_true", help="add an LLM-as-judge correctness score")
    ap.add_argument("--no-multilingual", action="store_true")
    ap.add_argument("--answer-limit", type=int, default=0, help="only send this many answerable questions to the LLM (saves daily token quota)")
    ap.add_argument("--ragas-limit", type=int, default=12, help="max questions sent to RAGAS (API quota)")
    ap.add_argument("--control-questions", type=int, default=8, help="questions used for judge control pairs")
    ap.add_argument("--ragas", action="store_true", help="run RAGAS metrics on the winning config (needs Gemini)")
    ap.add_argument("--judge-check", action="store_true", help="validate the LLM judge on known-answer control pairs")
    ap.add_argument("--judge-agreement", metavar="CSV", help="compute judge-vs-human agreement from a labelled CSV")
    args = ap.parse_args()
    if args.judge_agreement and not (args.judge or args.judge_check or args.ragas):
        # agreement is just arithmetic on a labelled CSV: no models, no API calls
        print(json.dumps(agreement_from_csv(Path(args.judge_agreement)), indent=2))
        return

    settings = Settings()
    if settings.effective_llm_provider in ("gemini", "groq"):  # long runs: throttle and wait out quota windows
        settings = settings.model_copy(update={
            "llm_requests_per_minute": settings.llm_requests_per_minute or (12 if settings.effective_llm_provider == "gemini" else 20),
            "rate_limit_patience_seconds": max(settings.rate_limit_patience_seconds, 90.0)})
    embedder, llm = build_embedder(settings), build_llm(settings)
    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    if args.no_multilingual:
        golden = [g for g in golden if g["type"] != "multilingual"]
    configs = json.loads(Path(args.configs).read_text(encoding="utf-8"))
    want_answers = not args.no_answers
    # 1) compare configurations with cheap retrieval-only runs (embeddings only, no LLM calls)
    results = [await evaluate_config(settings, embedder, llm, c, golden, Path(args.corpus), False, False) for c in configs]
    best_cfg = max(results, key=lambda r: (r["overall"]["mrr"], r["overall"]["recall@5"]))["config"]
    # 2) LLM answers / judge / RAGAS only for the winning configuration
    if want_answers:
        subset = golden
        if args.answer_limit:  # keep all unanswerable (cheap: gated before the LLM) + an even slice of answerable
            ans_q = [g for g in golden if g["answerable"]]
            step = len(ans_q) / min(args.answer_limit, len(ans_q))
            keep = {ans_q[int(i * step)]["id"] for i in range(min(args.answer_limit, len(ans_q)))}
            subset = [g for g in golden if not g["answerable"] or g["id"] in keep]
        full = await evaluate_config(settings, embedder, llm, best_cfg, subset, Path(args.corpus), True, args.judge)
        results = [merge_answer_stage(r, full) if r["config"]["name"] == best_cfg["name"] else r for r in results]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    # checkpoint: the expensive LLM stage is saved BEFORE judge/RAGAS so a later failure cannot lose it
    save_text(out / f"checkpoint_{settings.provider}_{stamp}.json", json.dumps({"configs": results}, indent=1, ensure_ascii=False))
    best = max(results, key=lambda r: (r["overall"]["mrr"], r["overall"]["recall@5"]))
    extras: dict = {}
    if args.judge_check:
        extras["judge_control_check"] = await judge_control_accuracy(llm, golden, args.control_questions)
    if args.judge:
        rows = [r for r in best["per_question"] if r.get("judge") is not None]
        extras["judge_mean"] = M.mean([r["judge"] for r in rows])
        export_for_human_labelling(rows, out / "judge_human_labelling.csv") if rows else None
    if args.judge_agreement:
        extras["judge_human_agreement"] = agreement_from_csv(Path(args.judge_agreement))
    if args.ragas:
        from evals.ragas_eval import build_ragas_models, run_ragas
        samples = [{"id": r["id"], "question": r["question"], "answer": r["answer"], "contexts": r["contexts"], "reference": r["reference"]}
                   for r in best["per_question"] if r.get("answer") and r.get("reference")]
        if len(samples) > args.ragas_limit:  # evenly spaced subset keeps API calls within quota
            step = len(samples) / args.ragas_limit
            samples = [samples[int(i * step)] for i in range(args.ragas_limit)]
        ragas_llm, ragas_emb = build_ragas_models(settings)
        groq = settings.effective_llm_provider == "groq"  # Groq: n must be 1, and tokens/min are tight
        extras["ragas"] = await asyncio.to_thread(run_ragas, samples, ragas_llm, ragas_emb,
                                                  strictness=1 if groq else 3, max_workers=1 if groq else 2)
    if tracing.init_tracing(settings):  # log per-question scores to Langfuse
        log_to_langfuse(best, extras)
    save_text(out / f"{settings.provider}_{stamp}.json", json.dumps({"configs": results, "extras": extras}, indent=1, ensure_ascii=False))
    md = render_markdown(settings.provider, results, settings) + render_extras(extras)
    save_text(out / f"latest_{settings.provider}.md", md)
    print(md)


if __name__ == "__main__":
    asyncio.run(main())
