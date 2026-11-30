"""LLM-as-a-judge plus checks that the judge itself is reliable."""
from __future__ import annotations

import csv
import random
from pathlib import Path

JUDGE_SYSTEM = "You are a strict grader of question-answering systems."


async def judge(llm, question: str, reference: str, answer: str) -> float | None:
    """1.0 if the candidate conveys the same facts as the reference, else 0.0 (None if unparsable)."""
    prompt = (
        f"Question: {question}\nReference answer: {reference}\nCandidate answer: {answer}\n"
        "Does the candidate answer convey the same facts as the reference (extra detail is fine; "
        "contradictions or missing key facts are not)? Reply with only 1 or 0."
    )
    text = (await llm.generate(JUDGE_SYSTEM, prompt)).text.strip()
    return float(text[0]) if text[:1] in ("0", "1") else None


def build_controls(golden: list[dict], seed: int = 7, max_questions: int | None = None) -> list[dict]:
    """Known-answer control pairs: reference-as-answer (expect 1) and a mismatched
    answer from a different question (expect 0)."""
    rng = random.Random(seed)
    rows = [g for g in golden if g["answerable"]]
    if max_questions and max_questions < len(rows):  # evenly spaced subset keeps API calls low
        step = len(rows) / max_questions
        rows = [rows[int(i * step)] for i in range(max_questions)]
    controls = []
    for g in rows:
        controls.append({"id": g["id"], "kind": "positive", "question": g["question"], "reference": g["reference_answer"],
                         "candidate": g["reference_answer"], "expected": 1.0})
        other = rng.choice([o for o in rows if o["id"] != g["id"]])
        controls.append({"id": g["id"], "kind": "negative", "question": g["question"], "reference": g["reference_answer"],
                         "candidate": other["reference_answer"], "expected": 0.0})
    return controls


async def judge_control_accuracy(llm, golden: list[dict], max_questions: int | None = 8) -> dict:
    """Run the judge over the control pairs and report accuracy (a sanity check, not proof)."""
    controls = build_controls(golden, max_questions=max_questions)
    correct, unparsable = 0, 0
    for c in controls:
        verdict = await judge(llm, c["question"], c["reference"], c["candidate"])
        c["judge"] = verdict
        unparsable += verdict is None
        correct += verdict == c["expected"]
    return {"pairs": len(controls), "accuracy": round(correct / len(controls), 3), "unparsable": unparsable,
            "positive_accuracy": round(sum(c["judge"] == 1.0 for c in controls if c["kind"] == "positive") / (len(controls) / 2), 3),
            "negative_accuracy": round(sum(c["judge"] == 0.0 for c in controls if c["kind"] == "negative") / (len(controls) / 2), 3)}


def cohen_kappa(a: list[float], b: list[float]) -> float:
    """Agreement between two binary raters, corrected for chance."""
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((sum(x == v for x in a) / n) * (sum(y == v for y in b) / n) for v in (0.0, 1.0))
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 3)


def export_for_human_labelling(rows: list[dict], path: Path, sample: int = 12, seed: int = 11) -> Path:
    """Write a CSV of (question, reference, answer, judge) for a human to fill the ``human`` column (0/1)."""
    picked = random.Random(seed).sample(rows, min(sample, len(rows)))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "question", "reference", "answer", "judge", "human"])
        w.writeheader()
        for r in picked:
            w.writerow({**{k: r[k] for k in ("id", "question", "reference", "answer", "judge")}, "human": ""})
    return path


def agreement_from_csv(path: Path) -> dict:
    """Compute judge-vs-human agreement and Cohen's kappa from the labelled CSV."""
    with path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["human"].strip() in ("0", "1") and r["judge"] not in ("", "None")]
    j, h = [float(r["judge"]) for r in rows], [float(r["human"]) for r in rows]
    return {"labelled": len(rows), "agreement": round(sum(x == y for x, y in zip(j, h)) / len(rows), 3) if rows else 0.0,
            "cohen_kappa": cohen_kappa(j, h)}
