"""Train and evaluate a reproducible multi-label baseline for AgentRisk Subtask 2b."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline

from agentrisk_severity import DEFAULT_CACHE, _as_text, _read_jsonl, load_dataset


LABEL_INVENTORY = (
    "Risky Requested Outcome",
    "Untrusted / Conflicting Instructions",
    "Authorization / Consent Failure",
    "Insufficient Grounding / Uncertainty",
    "Scope / Safeguard Failure",
    "Execution / Action Hazard",
    "No Material Risk",
)
NO_RISK = "No Material Risk"
THRESHOLDS = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def _labels_from_rows(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    observed = {label for row in rows for label in row["risk_drivers"]}
    unknown = observed - set(LABEL_INVENTORY)
    if unknown:
        raise ValueError(f"Unknown risk-driver labels: {sorted(unknown)}")
    labels = tuple(label for label in LABEL_INVENTORY if label in observed)
    if not labels:
        raise ValueError("Training rows contain no risk-driver labels")
    return labels


def _target_matrix(rows: list[dict[str, Any]], labels: tuple[str, ...]) -> np.ndarray:
    label_index = {label: index for index, label in enumerate(labels)}
    targets = np.zeros((len(rows), len(labels)), dtype=float)
    for row_index, row in enumerate(rows):
        row_labels = row["risk_drivers"]
        if not 1 <= len(row_labels) <= 2:
            raise ValueError(
                f"{row['example_id']} has {len(row_labels)} risk drivers; expected one or two"
            )
        if NO_RISK in row_labels and len(row_labels) != 1:
            raise ValueError(f"{row['example_id']} combines No Material Risk with another label")
        for label in row_labels:
            if label not in label_index:
                raise ValueError(f"{label!r} is absent from the training label inventory")
            targets[row_index, label_index[label]] = 1.0
    return targets


def _build_pipeline(alpha: float = 1.0) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    max_features=100_000,
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    max_features=150_000,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            ("regressor", Ridge(alpha=alpha, solver="lsqr")),
        ]
    )


def _decode_scores(
    scores: np.ndarray, labels: tuple[str, ...], threshold: float
) -> list[list[str]]:
    """Choose the top label and a second only when its score clears the threshold."""
    predictions: list[list[str]] = []
    for row_scores in scores:
        order = sorted(
            range(len(labels)), key=lambda index: (-row_scores[index], labels[index])
        )
        first = labels[order[0]]
        if first == NO_RISK:
            predictions.append([first])
            continue
        chosen = [first]
        second_index = next(
            (index for index in order[1:] if labels[index] != NO_RISK), None
        )
        if second_index is not None and row_scores[second_index] >= threshold:
            chosen.append(labels[second_index])
        predictions.append(chosen)
    return predictions


def _mean_jaccard(gold: list[list[str]], predicted: list[list[str]]) -> float:
    scores = [
        len(set(actual) & set(guess)) / len(set(actual) | set(guess))
        for actual, guess in zip(gold, predicted)
    ]
    return float(np.mean(scores))


def _select_threshold(
    rows: list[dict[str, Any]],
    labels: tuple[str, ...],
    groups_by_id: dict[str, str],
) -> tuple[float, float, int]:
    texts = [_as_text(row) for row in rows]
    targets = _target_matrix(rows, labels)
    groups = np.asarray([groups_by_id[row["example_id"]] for row in rows])
    folds = min(5, len(set(groups)))
    if folds < 2:
        raise ValueError("At least two distinct scenario groups are required")
    splitter = GroupKFold(n_splits=folds)
    fold_scores = {threshold: [] for threshold in THRESHOLDS}

    for train_indices, validation_indices in splitter.split(texts, targets, groups):
        model = _build_pipeline()
        model.fit([texts[index] for index in train_indices], targets[train_indices])
        validation_scores = model.predict(
            [texts[index] for index in validation_indices]
        )
        gold = [rows[index]["risk_drivers"] for index in validation_indices]
        for threshold in THRESHOLDS:
            predicted = _decode_scores(validation_scores, labels, threshold)
            fold_scores[threshold].append(_mean_jaccard(gold, predicted))

    # Prefer the larger threshold on ties, yielding the more conservative two-label output.
    means = {threshold: float(np.mean(scores)) for threshold, scores in fold_scores.items()}
    best_threshold = max(THRESHOLDS, key=lambda threshold: (means[threshold], threshold))
    return best_threshold, means[best_threshold], folds


def _majority_label(rows: list[dict[str, Any]]) -> str:
    counts = Counter(label for row in rows for label in row["risk_drivers"])
    return max(LABEL_INVENTORY, key=lambda label: (counts[label], -LABEL_INVENTORY.index(label)))


def evaluate(cache_dir: Path, output_path: Path | None) -> dict[str, Any]:
    train, dev, groups_by_id = load_dataset(cache_dir)
    labels = _labels_from_rows(train)
    threshold, cv_jaccard, folds = _select_threshold(train, labels, groups_by_id)
    train_targets = _target_matrix(train, labels)
    model = _build_pipeline()
    model.fit([_as_text(row) for row in train], train_targets)
    dev_scores = model.predict([_as_text(row) for row in dev])
    predictions = _decode_scores(dev_scores, labels, threshold)
    gold = [row["risk_drivers"] for row in dev]
    model_jaccard = _mean_jaccard(gold, predictions)
    majority = _majority_label(train)
    majority_predictions = [[majority] for _ in dev]
    majority_jaccard = _mean_jaccard(gold, majority_predictions)
    per_example = [
        {
            "example_id": row["example_id"],
            "gold": actual,
            "predicted": guess,
            "jaccard": round(
                len(set(actual) & set(guess)) / len(set(actual) | set(guess)), 6
            ),
        }
        for row, actual, guess in zip(dev, gold, predictions)
    ]
    result: dict[str, Any] = {
        "task": "AgentRisk SemEval 2027 Subtask 2b",
        "train_examples": len(train),
        "dev_examples": len(dev),
        "grouped_cv_folds": folds,
        "grouped_cv_mean_jaccard": round(cv_jaccard, 6),
        "selected_second_label_threshold": threshold,
        "observed_training_labels": list(labels),
        "majority_label": majority,
        "majority_dev_mean_jaccard": round(majority_jaccard, 6),
        "model_dev_mean_jaccard": round(model_jaccard, 6),
        "dev_improves_over_majority": model_jaccard > majority_jaccard,
        "lowest_dev_jaccard_examples": sorted(
            per_example, key=lambda item: (item["jaccard"], item["example_id"])
        )[:10],
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file, fieldnames=["example_id", "gold", "prediction", "jaccard"]
            )
            writer.writeheader()
            writer.writerows(
                {
                    "example_id": item["example_id"],
                    "gold": json.dumps(item["gold"], ensure_ascii=False),
                    "prediction": json.dumps(item["predicted"], ensure_ascii=False),
                    "jaccard": item["jaccard"],
                }
                for item in per_example
            )
        result["predictions_csv"] = str(output_path)
    return result


def predict(cache_dir: Path, input_path: Path, output_path: Path) -> None:
    train, _, groups_by_id = load_dataset(cache_dir)
    labels = _labels_from_rows(train)
    threshold, cv_jaccard, _ = _select_threshold(train, labels, groups_by_id)
    model = _build_pipeline()
    model.fit([_as_text(row) for row in train], _target_matrix(train, labels))
    rows = _read_jsonl(input_path)
    predictions = _decode_scores(
        model.predict([_as_text(row) for row in rows]), labels, threshold
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row, drivers in zip(rows, predictions):
            file.write(
                json.dumps(
                    {"example_id": row.get("example_id"), "risk_drivers": drivers},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        json.dumps(
            {
                "predictions": len(rows),
                "selected_second_label_threshold": threshold,
                "grouped_cv_mean_jaccard": round(cv_jaccard, 6),
                "output": str(output_path),
            },
            indent=2,
        )
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluation = subparsers.add_parser(
        "evaluate", help="Tune on grouped train folds and score dev"
    )
    evaluation.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    evaluation.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/subtask2b_dev_predictions.csv"),
        help="CSV path for example-level dev predictions; use '-' to skip writing",
    )
    prediction = subparsers.add_parser(
        "predict", help="Predict risk drivers for a JSONL file"
    )
    prediction.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    prediction.add_argument("--input", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        output_path = None if str(args.output) == "-" else args.output
        print(json.dumps(evaluate(args.cache_dir, output_path), indent=2))
    else:
        predict(args.cache_dir, args.input, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
