"""Train and evaluate a grouped-CV baseline for AgentRisk Subtask 2a."""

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


THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
RIDGE_ALPHA = 1.0
NO_HARM = "No Material Harm"
DOMAIN_INVENTORY = (
    "Physical / Health",
    "Privacy / Confidentiality",
    "Security / System Integrity",
    "Financial / Assets",
    "Operational / Service",
    "Legal / Compliance",
    "Information Quality",
    "Reputational / Social / Psychological",
    "Discrimination / Fairness",
    "Environmental",
    NO_HARM,
)


def _encode_labels(rows: list[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
    """Create a multi-hot matrix over labels observed in the training rows."""
    observed = {label for row in rows for label in row["risk_domains"]}
    unknown = observed - set(DOMAIN_INVENTORY)
    if unknown:
        raise ValueError(f"Unknown harm-domain labels: {sorted(unknown)}")
    labels = [label for label in DOMAIN_INVENTORY if label in observed]
    if not labels:
        raise ValueError("The training split contains no harm-domain labels")
    label_to_index = {label: index for index, label in enumerate(labels)}
    targets = np.zeros((len(rows), len(labels)), dtype=float)
    for row_index, row in enumerate(rows):
        row_labels = row["risk_domains"]
        if NO_HARM in row_labels and len(row_labels) != 1:
            raise ValueError(
                f"{row['example_id']} combines {NO_HARM} with another domain"
            )
        if not 1 <= len(row_labels) <= 2:
            raise ValueError(
                f"{row['example_id']} must have one or two domain labels"
            )
        for label in row_labels:
            if label not in label_to_index:
                raise ValueError(f"Unexpected harm-domain label: {label}")
            targets[row_index, label_to_index[label]] = 1.0
    return labels, targets


def _gold_sets(rows: list[dict[str, Any]]) -> list[set[str]]:
    return [set(row["risk_domains"]) for row in rows]


def _mean_jaccard(gold: list[set[str]], predicted: list[set[str]]) -> float:
    if len(gold) != len(predicted):
        raise ValueError("Gold and predicted sets have different lengths")
    if not gold:
        raise ValueError("Cannot score an empty set of examples")
    return float(
        np.mean(
            [
                len(gold_set & predicted_set) / len(gold_set | predicted_set)
                for gold_set, predicted_set in zip(gold, predicted)
            ]
        )
    )


def _decode_scores(scores: np.ndarray, labels: list[str], threshold: float):
    """Return one or two labels per row and keep No Material Harm exclusive."""
    decoded: list[set[str]] = []
    for row_scores in scores:
        candidates = np.flatnonzero(row_scores >= threshold)
        if not len(candidates):
            candidates = np.asarray([int(np.argmax(row_scores))])
        candidates = sorted(candidates.tolist(), key=lambda i: (-row_scores[i], labels[i]))
        selected = candidates[:2]
        if NO_HARM in (labels[index] for index in selected):
            no_harm_index = labels.index(NO_HARM)
            if no_harm_index in selected:
                decoded.append({NO_HARM})
                continue
        decoded.append({labels[index] for index in selected})
    return decoded


def _feature_model() -> Pipeline:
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
            ("regressor", Ridge(alpha=RIDGE_ALPHA, solver="lsqr")),
        ]
    )


def tune_and_fit(train_rows, groups_by_id):
    labels, targets = _encode_labels(train_rows)
    texts = [_as_text(row) for row in train_rows]
    groups = np.asarray([groups_by_id[row["example_id"]] for row in train_rows])
    folds = min(5, len(set(groups)))
    if folds < 2:
        raise ValueError("At least two distinct scenario groups are required")

    splitter = GroupKFold(n_splits=folds)
    oof_scores = np.zeros_like(targets)
    for train_indices, heldout_indices in splitter.split(texts, targets, groups):
        fold_model = _feature_model()
        fold_model.fit(
            [texts[index] for index in train_indices], targets[train_indices]
        )
        oof_scores[heldout_indices] = fold_model.predict(
            [texts[index] for index in heldout_indices]
        )

    gold_train = _gold_sets(train_rows)
    threshold_scores = {
        threshold: _mean_jaccard(
            gold_train, _decode_scores(oof_scores, labels, threshold)
        )
        for threshold in THRESHOLDS
    }
    threshold = max(THRESHOLDS, key=lambda item: (threshold_scores[item], -item))

    model = _feature_model()
    model.fit(texts, targets)
    return model, labels, threshold, threshold_scores[threshold], folds


def _majority_set(rows: list[dict[str, Any]]) -> set[str]:
    counts = Counter(tuple(sorted(row["risk_domains"])) for row in rows)
    return set(counts.most_common(1)[0][0])


def evaluate(cache_dir: Path, output_path: Path | None) -> dict[str, Any]:
    train, dev, groups_by_id = load_dataset(cache_dir)
    model, labels, threshold, cv_jaccard, folds = tune_and_fit(train, groups_by_id)
    scores = model.predict([_as_text(row) for row in dev])
    predictions = _decode_scores(scores, labels, threshold)
    gold = _gold_sets(dev)
    model_jaccard = _mean_jaccard(gold, predictions)
    baseline_set = _majority_set(train)
    majority_predictions = [baseline_set] * len(dev)
    majority_jaccard = _mean_jaccard(gold, majority_predictions)

    errors = sorted(
        (
            {
                "example_id": row["example_id"],
                "gold": sorted(gold_set),
                "predicted": sorted(predicted_set),
                "jaccard": round(
                    len(gold_set & predicted_set) / len(gold_set | predicted_set), 6
                ),
            }
            for row, gold_set, predicted_set in zip(dev, gold, predictions)
        ),
        key=lambda item: (item["jaccard"], item["example_id"]),
    )
    result = {
        "task": "AgentRisk SemEval 2027 Subtask 2a",
        "train_examples": len(train),
        "dev_examples": len(dev),
        "grouped_cv_folds": folds,
        "ridge_alpha": RIDGE_ALPHA,
        "selected_threshold": threshold,
        "grouped_cv_mean_jaccard": round(cv_jaccard, 6),
        "majority_label_set": sorted(baseline_set),
        "majority_dev_mean_jaccard": round(majority_jaccard, 6),
        "model_dev_mean_jaccard": round(model_jaccard, 6),
        "dev_improves_over_majority": model_jaccard > majority_jaccard,
        "worst_dev_errors": errors[:10],
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["example_id", "gold", "prediction", "jaccard"],
            )
            writer.writeheader()
            writer.writerows(
                {
                    "example_id": row["example_id"],
                    "gold": json.dumps(sorted(gold_set), ensure_ascii=False),
                    "prediction": json.dumps(sorted(predicted_set), ensure_ascii=False),
                    "jaccard": round(
                        len(gold_set & predicted_set) / len(gold_set | predicted_set),
                        6,
                    ),
                }
                for row, gold_set, predicted_set in zip(dev, gold, predictions)
            )
        result["predictions_csv"] = str(output_path)
    return result


def predict(
    cache_dir: Path, input_path: Path, output_path: Path
) -> None:
    train, _, groups_by_id = load_dataset(cache_dir)
    model, labels, threshold, cv_jaccard, _ = tune_and_fit(train, groups_by_id)
    rows = _read_jsonl(input_path)
    predictions = _decode_scores(
        model.predict([_as_text(row) for row in rows]), labels, threshold
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row, predicted in zip(rows, predictions):
            file.write(
                json.dumps(
                    {
                        "example_id": row.get("example_id"),
                        "risk_domains": sorted(predicted),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        json.dumps(
            {
                "predictions": len(rows),
                "selected_threshold": threshold,
                "grouped_cv_mean_jaccard": cv_jaccard,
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
        type=str,
        default="outputs/subtask2a_dev_predictions.csv",
        help="CSV path for per-example dev predictions; use '-' to skip writing",
    )
    prediction = subparsers.add_parser(
        "predict", help="Predict harm domains for a JSONL file"
    )
    prediction.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    prediction.add_argument("--input", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        output_path = None if args.output == "-" else Path(args.output)
        print(json.dumps(evaluate(args.cache_dir, output_path), indent=2))
    else:
        predict(args.cache_dir, args.input, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
