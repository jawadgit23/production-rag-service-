"""Tests for the LangGraph pipeline, Langfuse wiring and the judge utilities."""
from __future__ import annotations

import asyncio

from app import tracing
from app.config import Settings
from evals.judge import build_controls, cohen_kappa, judge, judge_control_accuracy
from tests.conftest import PYTHON_TEXT, make_pdf, upload


def test_qa_pipeline_is_a_langgraph_with_expected_nodes(client):
    graph = client.app.state.container.qa_graph.get_graph()
    assert {"validate_and_scope", "retrieve", "generate", "below_threshold", "no_documents"} <= set(graph.nodes)


def test_graph_routes_refusals_without_calling_llm(client, auth):
    called = []

    async def spy(*a, **k):
        called.append(1)
        raise AssertionError("LLM must not be called on a refusal branch")

    client.app.state.container.llm.generate = spy
    upload(client, auth, "python.pdf", make_pdf(PYTHON_TEXT))
    b = client.post("/api/chat/ask", headers=auth, json={"question": "Quokka marsupial habitat Tasmania?"}).json()
    assert b["refused"] and b["refusal_reason"] == "below_similarity_threshold" and not called


def test_tracing_disabled_without_keys(settings):
    assert tracing.init_tracing(settings) is False
    assert tracing.graph_config("x") == {"run_name": "x"}


def test_tracing_enabled_with_keys_and_app_still_works(tmp_path, monkeypatch):
    """Tracing on must never break a request. The Langfuse client is stubbed so no exporter
    thread or network connection is started (a real one logs errors when pytest exits)."""
    import os

    import langfuse.langchain

    from langchain_core.callbacks import BaseCallbackHandler

    class DummyHandler(BaseCallbackHandler):  # stands in for langfuse.langchain.CallbackHandler
        pass

    monkeypatch.setattr(langfuse.langchain, "CallbackHandler", DummyHandler)
    monkeypatch.setattr(tracing, "flush", lambda: None)
    s = Settings(_env_file=None, provider="local", qdrant_path=":memory:", database_path=":memory:", upload_dir=str(tmp_path),
                 similarity_threshold=0.25, langfuse_public_key="pk-test", langfuse_secret_key="sk-test",
                 langfuse_host="http://127.0.0.1:9", jwt_secret="x" * 16)
    from fastapi.testclient import TestClient
    from app.main import create_app
    from tests.conftest import register
    try:
        with TestClient(create_app(s)) as c:
            assert tracing.is_enabled()
            cfg = tracing.graph_config("rag_ask", "u1")
            assert isinstance(cfg["callbacks"][0], DummyHandler) and cfg["metadata"]["langfuse_user_id"] == "u1"
            h = register(c)
            upload(c, h, "python.pdf", make_pdf(PYTHON_TEXT))
            r = c.post("/api/chat/ask", headers=h, json={"question": "What does the GIL do in CPython?"})
            assert r.status_code == 200 and not r.json()["refused"]
    finally:
        tracing._enabled = False
        for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"):
            os.environ.pop(key, None)


class ScriptedJudge:
    """Stub judge: says 1 when the candidate equals the reference text."""
    name = "stub"

    async def generate(self, system, prompt):
        from app.generation import LLMResult
        ref = prompt.split("Reference answer: ")[1].split("\n")[0]
        cand = prompt.split("Candidate answer: ")[1].split("\n")[0]
        return LLMResult("1" if ref == cand else "0")


def test_judge_controls_and_accuracy():
    golden = [{"id": f"q{i}", "answerable": True, "question": f"Q{i}?", "reference_answer": f"Answer {i}"} for i in range(6)]
    controls = build_controls(golden)
    assert len(controls) == 12 and {c["expected"] for c in controls} == {0.0, 1.0}
    res = asyncio.run(judge_control_accuracy(ScriptedJudge(), golden))
    assert res["accuracy"] == 1.0 and res["unparsable"] == 0


def test_unparsable_judge_is_flagged():
    class Garbage:
        async def generate(self, system, prompt):
            from app.generation import LLMResult
            return LLMResult("maybe?")
    assert asyncio.run(judge(Garbage(), "q", "r", "a")) is None


def test_cohen_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == -1.0


def test_rate_limit_delay_parsing():
    from app.utils import rate_limit_delay
    err = Exception("429 RESOURCE_EXHAUSTED ... Please retry in 58.09s.")
    assert round(rate_limit_delay(err)) == 58
    assert rate_limit_delay(Exception("500 boom")) is None


def test_patient_retry_waits_out_429(monkeypatch):
    from app import utils
    sleeps, calls = [], []

    async def fake_sleep(s): sleeps.append(s)
    monkeypatch.setattr(utils.asyncio, "sleep", fake_sleep)

    async def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise Exception("429 RESOURCE_EXHAUSTED retry in 5s")
        return "ok"
    assert asyncio.run(utils.call_with_retries(flaky, what="x", timeout=5, retries=1, patience=90)) == "ok"
    assert sleeps and sleeps[0] >= 5


def test_fail_fast_without_patience(monkeypatch):
    import pytest
    from app import utils
    from app.errors import ServiceUnavailable

    async def fake_sleep(s): pass
    monkeypatch.setattr(utils.asyncio, "sleep", fake_sleep)

    async def always429(): raise Exception("429 RESOURCE_EXHAUSTED retry in 50s")
    with pytest.raises(ServiceUnavailable):
        asyncio.run(utils.call_with_retries(always429, what="x", timeout=5, retries=2))


def test_throttle_spaces_calls():
    from app.utils import AsyncThrottle
    t = AsyncThrottle(60_000)  # 1ms interval
    assert t.interval == 0.001
    assert AsyncThrottle(0).interval == 0


def test_ragas_embeddings_adapter_works_inside_a_running_loop():
    """Regression: RAGAS calls the adapter from inside an event loop."""
    from app.ingestion.embeddings import LocalHashEmbeddings
    from evals.ragas_eval import ProviderEmbeddings

    emb = ProviderEmbeddings(LocalHashEmbeddings())

    async def inside_loop():
        sync_vec = emb.embed_query("global interpreter lock")          # sync call while a loop is running
        async_vec = await emb.aembed_query("global interpreter lock")  # native async path
        docs = await emb.aembed_documents(["a b", "c d"])
        return sync_vec, async_vec, docs

    sync_vec, async_vec, docs = asyncio.run(inside_loop())
    assert sync_vec == async_vec and len(docs) == 2 and len(sync_vec) == 384


def test_results_saved_as_utf8(tmp_path):
    """Regression: Windows cp1252 could not encode U+2011 in result files."""
    from evals.run_evaluation import save_text
    p = tmp_path / "r.json"
    save_text(p, "non\u2011breaking hyphen \u0627\u0631\u062f\u0648")
    assert p.read_bytes().decode("utf-8").startswith("non\u2011breaking")


def test_run_ragas_accepts_groq_safe_settings():
    import inspect
    from evals.ragas_eval import run_ragas
    params = inspect.signature(run_ragas).parameters
    assert params["strictness"].default == 3 and "max_workers" in params


def test_merge_keeps_full_retrieval_and_adds_answer_metrics():
    from evals.run_evaluation import merge_answer_stage
    ret = {"overall": {"hit@5": 0.9, "mrr": 0.8}, "per_question": [{"id": "q1", "top1": 0.5}, {"id": "q2", "top1": 0.4}], "chunks": 19}
    ans = {"overall": {"hit@5": 1.0, "mrr": 1.0, "token_f1": 0.7}, "per_question": [{"id": "q1", "top1": 0.5, "refused": False}]}
    m = merge_answer_stage(ret, ans)
    assert m["overall"] == {"hit@5": 0.9, "mrr": 0.8, "token_f1": 0.7}
    assert m["per_question"][0]["refused"] is False and "refused" not in m["per_question"][1]


def test_judge_agreement_flag_alone_makes_no_model_calls(tmp_path, monkeypatch, capsys):
    """Regression: --judge-agreement used to re-run the whole (token-hungry) evaluation."""
    import csv
    from evals import run_evaluation

    path = tmp_path / "labels.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "question", "reference", "answer", "judge", "human"])
        w.writeheader()
        for i, (j, h) in enumerate([("1.0", "1"), ("1.0", "1"), ("0.0", "0"), ("1.0", "0")]):
            w.writerow({"id": f"q{i}", "question": "q", "reference": "r", "answer": "a", "judge": j, "human": h})

    def boom(*a, **k):
        raise AssertionError("no model must be built for --judge-agreement alone")

    monkeypatch.setattr(run_evaluation, "build_embedder", boom)
    monkeypatch.setattr(run_evaluation, "build_llm", boom)
    monkeypatch.setattr("sys.argv", ["run_evaluation", "--judge-agreement", str(path)])
    asyncio.run(run_evaluation.main())
    out = capsys.readouterr().out
    assert '"labelled": 4' in out and '"agreement": 0.75' in out


def test_select_context_keeps_only_best_chunks_above_threshold():
    from app.ingestion.storage import Hit
    from app.retrieval import select_context
    hits = [Hit(f"d:{i}", "d", "f.pdf", 1, None, i, "t", s) for i, s in enumerate([0.8, 0.6, 0.5, 0.45, 0.2])]
    assert [h.score for h in select_context(hits, 0.4, 3)] == [0.8, 0.6, 0.5]   # capped at 3
    assert [h.score for h in select_context(hits, 0.55, 3)] == [0.8, 0.6]       # threshold applied
    assert select_context(hits, 0.9, 3) == []


def test_llm_only_receives_selected_passages_and_ui_marks_them(client, auth):
    from tests.conftest import make_pdf, upload
    from tests.conftest import PYTHON_TEXT
    seen = {}
    real = client.app.state.container.llm.generate

    async def spy(system, prompt):
        seen["sources"] = prompt.count("<source id=")
        return await real(system, prompt)

    client.app.state.container.llm.generate = spy
    upload(client, auth, "a.pdf", make_pdf(PYTHON_TEXT))
    b = client.post("/api/chat/ask", headers=auth, json={"question": "What does the GIL do in CPython?"}).json()
    used = [c for c in b["retrieved_chunks"] if c["used_for_answer"]]
    assert seen["sources"] == len(used) <= client.app.state.container.settings.generation_top_k
    assert b["retrieved_count"] >= len(used) >= 1


def test_prompt_asks_for_direct_answers():
    from app.generation import SYSTEM_PROMPT
    assert "Answer ONLY the specific question asked" in SYSTEM_PROMPT


# ----------------------------- hybrid retrieval + roadmap-style chunking -----------------------------
ROADMAP = (
    "Week 1: HTML + Intro to CSS Learn HTML5 semantic tags forms lists tables images Project: Basic portfolio page "
    "Week 2: CSS Layouts + Responsive Design Flexbox and Grid Project: Responsive landing page "
    "Week 3: Advanced CSS + Git Animations keyframes Git and GitHub basics Project: Multi-section product homepage "
    "Week 11: Capstone Project Plan and build a complete React site Responsive and deployed "
    "Week 12: Polish Resume GitHub Upload projects Create LinkedIn resume and portfolio website"
)


def test_split_marked_items_gives_one_item_per_week():
    from app.ingestion.chunking import split_marked_items
    items = split_marked_items(ROADMAP)
    assert len(items) == 5 and items[0].startswith("Week 1:") and items[3].startswith("Week 11:")
    assert split_marked_items("Plain prose with no markers at all. Another sentence here.") == ["Plain prose with no markers at all. Another sentence here."]


def test_roadmap_pdf_is_stored_one_passage_per_week(client, auth):
    from tests.conftest import make_pdf, upload
    r = upload(client, auth, "roadmap.pdf", make_pdf(ROADMAP)).json()
    assert r["chunk_count"] == 5


def test_hybrid_finds_exact_week_when_meaning_scores_are_low(client, auth):
    """Regression: 'tell me week 1 plan only?' returned a refusal because dense scores were all low."""
    from tests.conftest import make_pdf, upload
    client.app.state.container.settings.similarity_threshold = 0.9  # dense alone can never pass
    upload(client, auth, "roadmap.pdf", make_pdf(ROADMAP))
    b = client.post("/api/chat/ask", headers=auth, json={"question": "tell me week 1 plan only?"}).json()
    used = [c for c in b["retrieved_chunks"] if c["used_for_answer"]]
    assert used and used[0]["text"].startswith("Week 1:")
    assert all(not c["text"].startswith("Week 11:") for c in used)   # numbers must match exactly
    assert used[0]["source_id"] == "S1" and used[0]["keyword_match"] >= 0.6


def test_week_11_does_not_match_week_1(client, auth):
    from tests.conftest import make_pdf, upload
    client.app.state.container.settings.similarity_threshold = 0.9
    upload(client, auth, "roadmap.pdf", make_pdf(ROADMAP))
    b = client.post("/api/chat/ask", headers=auth, json={"question": "what is in week 11?"}).json()
    used = [c["text"][:8] for c in b["retrieved_chunks"] if c["used_for_answer"]]
    assert used == ["Week 11:"]


def test_unrelated_question_still_refused_with_hybrid(client, auth):
    from tests.conftest import make_pdf, upload
    upload(client, auth, "roadmap.pdf", make_pdf(ROADMAP))
    b = client.post("/api/chat/ask", headers=auth, json={"question": "How do I bake a chocolate cake?"}).json()
    assert b["refused"] and b["retrieved_chunks"] and not any(c["used_for_answer"] for c in b["retrieved_chunks"])


def test_bm25_rrf_and_coverage_basics():
    from app.hybrid import BM25, coverage, rrf, tokenize
    docs = [tokenize("Week 1 HTML basics"), tokenize("Week 11 capstone project")]
    bm = BM25(docs)
    s = bm.scores(tokenize("week 11"))
    assert s[1] > s[0]
    assert coverage(tokenize("week 11 capstone"), docs[1]) == (1.0, 3, True)
    assert coverage(tokenize("week 11"), docs[0])[2] is False       # numbers must be present
    fused = rrf([["a", "b"], ["b", "c"]], k=60)
    assert max(fused, key=fused.get) == "b"
