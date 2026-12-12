"""Evaluation script comparing dictionary-only vs. dictionary + fuzzy skill detection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.extractor import SkillExtractor
from src.parser import parse_resume_text

LABELS_PATH = Path(__file__).resolve().parent / "data" / "labels.json"


@dataclass
class EvalMetrics:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


def compute_metrics(predicted: set[str], expected: set[str]) -> EvalMetrics:
    """Compute precision, recall, and F1 for a single predicted/expected skill set."""
    tp = len(predicted & expected)
    fp = len(predicted - expected)
    fn = len(expected - predicted)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return EvalMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        tp=tp,
        fp=fp,
        fn=fn,
    )


def evaluate_mode(
    extractor: SkillExtractor,
    records: list[dict],
    use_fuzzy: bool,
) -> tuple[list[tuple[str, EvalMetrics, set[str], set[str]]], EvalMetrics, tuple[float, float, float]]:
    """Run evaluation across all labeled resumes for one matching mode."""
    per_resume: list[tuple[str, EvalMetrics, set[str], set[str]]] = []
    total_tp = total_fp = total_fn = 0

    for item in records:
        parsed = parse_resume_text(item["text"])
        extracted = extractor.extract(parsed, use_fuzzy=use_fuzzy)
        predicted = set(extracted.keys())
        expected = set(item["expected_skills"])

        metrics = compute_metrics(predicted, expected)
        false_positives = predicted - expected
        false_negatives = expected - predicted
        per_resume.append((item["id"], metrics, false_positives, false_negatives))

        total_tp += metrics.tp
        total_fp += metrics.fp
        total_fn += metrics.fn

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_p * micro_r / (micro_p + micro_r)
        if (micro_p + micro_r) > 0
        else 0.0
    )
    micro = EvalMetrics(
        precision=micro_p,
        recall=micro_r,
        f1=micro_f1,
        tp=total_tp,
        fp=total_fp,
        fn=total_fn,
    )

    n = len(per_resume) or 1
    macro_p = sum(m.precision for _, m, _, _ in per_resume) / n
    macro_r = sum(m.recall for _, m, _, _ in per_resume) / n
    macro_f1 = sum(m.f1 for _, m, _, _ in per_resume) / n
    return per_resume, micro, (macro_p, macro_r, macro_f1)


def main(labels_path: Path = LABELS_PATH) -> None:
    with labels_path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)

    extractor = SkillExtractor()

    for label, use_fuzzy in (
        ("Dictionary-Only (spaCy PhraseMatcher)", False),
        ("Dictionary + Fuzzy (PhraseMatcher + rapidfuzz)", True),
    ):
        per_resume, micro, macro = evaluate_mode(extractor, records, use_fuzzy=use_fuzzy)
        print("=" * 74)
        print(f"MODE: {label}")
        print("=" * 74)
        print(f"{'Resume ID':<30} {'Prec':>8} {'Recall':>8} {'F1':>8}  {'TP/FP/FN'}")
        print("-" * 74)
        for resume_id, m, fps, fns in per_resume:
            print(
                f"{resume_id:<30} {m.precision:>8.3f} {m.recall:>8.3f} {m.f1:>8.3f}  "
                f"{m.tp}/{m.fp}/{m.fn}"
            )
            if fps:
                print(f"    False Positives: {sorted(fps)}")
            if fns:
                print(f"    Missed (FN):     {sorted(fns)}")
        print("-" * 74)
        print(
            f"{'Micro Average':<30} {micro.precision:>8.3f} {micro.recall:>8.3f} {micro.f1:>8.3f}"
        )
        print(
            f"{'Macro Average':<30} {macro[0]:>8.3f} {macro[1]:>8.3f} {macro[2]:>8.3f}"
        )
        print()


if __name__ == "__main__":
    main()
