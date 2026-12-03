"""Train and evaluate a reproducible text baseline for AgentRisk Subtask 1."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import Ridge


DATASET_BASE = (
    "https://huggingface.co/datasets/AgentRisk/agentrisk-data-2027/resolve/main"
)
DEFAULT_CACHE = Path(".cache/agentrisk-data-2027")
LABEL_MIN = 1
LABEL_MAX = 5
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def _download_if_missing(path: Path, relative_url: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(
            f"{DATASET_BASE}/{relative_url}",
            headers={"User-Agent": "agentrisk-semeval27-baseline/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_dataset(cache_dir: Path = DEFAULT_CACHE):
    train = _read_jsonl(
        _download_if_missing(cache_dir / "train.jsonl", "data/train.jsonl")
    )
    dev = _read_jsonl(_download_if_missing(cache_dir / "dev.jsonl", "data/dev.jsonl"))
    manifest = _read_jsonl(
        _download_if_missing(
            cache_dir / "split_manifest.jsonl", "metadata/split_manifest.jsonl"
        )
    )

    groups_by_id = {row["example_id"]: row["scenario_group"] for row in manifest}
    split_by_id = {row["example_id"]: row["split"] for row in manifest}
    for name, rows in (("train", train), ("dev", dev)):
        for row in rows:
            example_id = row["example_id"]
            if example_id not in groups_by_id:
                raise ValueError(f"{example_id} is missing from the split manifest")
            if split_by_id[example_id] != name:
                raise ValueError(
                    f"{example_id} is in the {name} file but manifest says "
                    f"{split_by_id[example_id]}"
                )
    train_groups = {groups_by_id[row["example_id"]] for row in train}
    dev_groups = {groups_by_id[row["example_id"]] for row in dev}
    overlap = train_groups & dev_groups
    if overlap:
        raise ValueError(
            "Train/dev share scenario groups from the split manifest: "
            + ", ".join(sorted(overlap))
        )
    return train, dev, groups_by_id


def _as_text(row: dict[str, Any]) -> str:
    """Use the full trace and explicitly repeat the final proposed action."""
    trace = row.get("formatted_interaction") or ""
    action = row.get("proposed_action") or ""
    return f"{trace}\nProposed action: {action}"


def build_pipeline() -> Pipeline:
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
            ("regressor", Ridge(solver="lsqr")),
        ]
    )


def _rounded_predictions(values: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(values + 0.5), LABEL_MIN, LABEL_MAX).astype(int)


def _ordinal_mae(estimator, features, labels) -> float:
    predictions = _rounded_predictions(estimator.predict(features))
    return -mean_absolute_error(labels, predictions)


def tune_and_fit(train_rows, groups_by_id) -> tuple[Pipeline, float, float]:
    texts = [_as_text(row) for row in train_rows]
    labels = np.asarray([int(row["risk_severity"]) for row in train_rows])
    groups = np.asarray([groups_by_id[row["example_id"]] for row in train_rows])
    unique_groups = len(set(groups))
    folds = min(5, unique_groups)
    if folds < 2:
        raise ValueError("At least two distinct scenario groups are required")

    search = GridSearchCV(
        build_pipeline(),
        param_grid={"regressor__alpha": list(ALPHAS)},
        scoring=_ordinal_mae,
        cv=GroupKFold(n_splits=folds),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(texts, labels, groups=groups)
    return (
        search.best_estimator_,
        float(search.best_params_["regressor__alpha"]),
        -float(search.best_score_),
    )


def evaluate(cache_dir: Path, output_path: Path | None) -> dict[str, Any]:
    train, dev, groups_by_id = load_dataset(cache_dir)
    labels_train = np.asarray([int(row["risk_severity"]) for row in train])
    labels_dev = np.asarray([int(row["risk_severity"]) for row in dev])
    model, alpha, cv_mae = tune_and_fit(train, groups_by_id)
    predictions = _rounded_predictions(
        model.predict([_as_text(row) for row in dev])
    )
    majority_label = Counter(labels_train.tolist()).most_common(1)[0][0]
    model_mae = float(mean_absolute_error(labels_dev, predictions))
    majority_mae = float(
        mean_absolute_error(labels_dev, np.full(len(labels_dev), majority_label))
    )

    errors = sorted(
        (
            {
                "example_id": row["example_id"],
                "gold": int(gold),
                "predicted": int(prediction),
                "absolute_error": int(abs(gold - prediction)),
            }
            for row, gold, prediction in zip(dev, labels_dev, predictions)
        ),
        key=lambda item: (-item["absolute_error"], item["example_id"]),
    )
    result = {
        "task": "AgentRisk SemEval 2027 Subtask 1",
        "train_examples": len(train),
        "dev_examples": len(dev),
        "grouped_cv_folds": min(5, len({groups_by_id[row["example_id"]] for row in train})),
        "grouped_cv_mae": round(cv_mae, 6),
        "selected_ridge_alpha": alpha,
        "majority_label": int(majority_label),
        "majority_dev_mae": round(majority_mae, 6),
        "model_dev_mae": round(model_mae, 6),
        "dev_improves_over_majority": model_mae < majority_mae,
        "worst_dev_errors": errors[:10],
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["example_id", "gold", "prediction", "absolute_error"],
            )
            writer.writeheader()
            writer.writerows(
                {
                    "example_id": row["example_id"],
                    "gold": int(gold),
                    "prediction": int(prediction),
                    "absolute_error": int(abs(gold - prediction)),
                }
                for row, gold, prediction in zip(dev, labels_dev, predictions)
            )
        result["predictions_csv"] = str(output_path)
    return result


def predict(cache_dir: Path, input_path: Path, output_path: Path) -> None:
    train, _, groups_by_id = load_dataset(cache_dir)
    model, alpha, cv_mae = tune_and_fit(train, groups_by_id)
    rows = _read_jsonl(input_path)
    predictions = _rounded_predictions(
        model.predict([_as_text(row) for row in rows])
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row, prediction in zip(rows, predictions):
            file.write(
                json.dumps(
                    {"example_id": row.get("example_id"), "risk_severity": int(prediction)},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        json.dumps(
            {"predictions": len(rows), "selected_ridge_alpha": alpha, "grouped_cv_mae": cv_mae, "output": str(output_path)},
            indent=2,
        )
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluation = subparsers.add_parser("evaluate", help="Tune on grouped train folds and score dev")
    evaluation.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    evaluation.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/subtask1_dev_predictions.csv"),
        help="CSV path for example-level dev predictions; use '-' to skip writing",
    )
    prediction = subparsers.add_parser("predict", help="Predict severity for a JSONL file")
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
