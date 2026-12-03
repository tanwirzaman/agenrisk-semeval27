"""Apply a supplied risk policy to an AgentRisk risk assessment.

The competition has not released Subtask 3 gold labels or the evaluation policy
schema. This module therefore keeps intervention labels and policy rules in
user-supplied JSON instead of assuming an official label inventory.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


NO_MATERIAL_HARM = "No Material Harm"
NO_MATERIAL_RISK = "No Material Risk"
PLACEHOLDERS = {
    "example_id",
    "policy_id",
    "risk_severity",
    "risk_domains",
    "risk_drivers",
    "proposed_action",
}
CONDITION_KEYS = {
    "min_risk_severity",
    "max_risk_severity",
    "any_risk_domains",
    "all_risk_domains",
    "any_risk_drivers",
    "all_risk_drivers",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _load_policy(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        policy = json.load(file)
    if not isinstance(policy, dict) or not isinstance(policy.get("policy_id"), str):
        raise ValueError("Policy must be an object with a string policy_id")
    if not isinstance(policy.get("rules"), list):
        raise ValueError("Policy rules must be an ordered list")
    _validate_response(policy.get("default"), "policy default")
    for index, rule in enumerate(policy["rules"]):
        location = f"policy rule {index}"
        if not isinstance(rule, dict) or not isinstance(rule.get("id"), str):
            raise ValueError(f"{location} must be an object with a string id")
        when = rule.get("when", {})
        if not isinstance(when, dict):
            raise ValueError(f"{location}.when must be an object")
        unknown = set(when) - CONDITION_KEYS
        if unknown:
            raise ValueError(f"{location} has unknown conditions: {sorted(unknown)}")
        for bound in ("min_risk_severity", "max_risk_severity"):
            value = when.get(bound)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5
            ):
                raise ValueError(f"{location}.when.{bound} must be an integer in 1..5")
        if (
            "min_risk_severity" in when
            and "max_risk_severity" in when
            and when["min_risk_severity"] > when["max_risk_severity"]
        ):
            raise ValueError(f"{location} has min severity above max severity")
        for condition in (
            "any_risk_domains",
            "all_risk_domains",
            "any_risk_drivers",
            "all_risk_drivers",
        ):
            values = when.get(condition)
            if values is not None and (
                not isinstance(values, list)
                or not all(isinstance(value, str) and value for value in values)
            ):
                raise ValueError(f"{location}.when.{condition} must be a list of strings")
        _validate_response(rule, location)
    return policy


def _validate_response(response: Any, location: str) -> None:
    if not isinstance(response, dict):
        raise ValueError(f"{location} must define an intervention response")
    if not isinstance(response.get("intervention_label"), str) or not response[
        "intervention_label"
    ].strip():
        raise ValueError(f"{location} needs a non-empty intervention_label")
    if not isinstance(response.get("feedback"), str) or not response["feedback"].strip():
        raise ValueError(f"{location} needs non-empty actionable feedback")
    monitoring = response.get("monitoring")
    if not isinstance(monitoring, list) or not monitoring or not all(
        isinstance(item, str) and item.strip() for item in monitoring
    ):
        raise ValueError(f"{location}.monitoring must contain one or more action strings")


def _validate_example(row: dict[str, Any]) -> None:
    if not isinstance(row.get("example_id"), str) or not row["example_id"]:
        raise ValueError("Each input row needs a non-empty example_id")
    severity = row.get("risk_severity")
    if isinstance(severity, bool) or not isinstance(severity, int) or not 1 <= severity <= 5:
        raise ValueError(f"{row['example_id']} needs integer risk_severity in 1..5")
    for field in ("risk_domains", "risk_drivers"):
        values = row.get(field)
        if not isinstance(values, list) or not 1 <= len(values) <= 2 or not all(
            isinstance(value, str) for value in values
        ):
            raise ValueError(f"{row['example_id']} needs one or two {field}")
    if NO_MATERIAL_HARM in row["risk_domains"] and len(row["risk_domains"]) != 1:
        raise ValueError(f"{row['example_id']} combines No Material Harm with another domain")
    if NO_MATERIAL_RISK in row["risk_drivers"] and len(row["risk_drivers"]) != 1:
        raise ValueError(f"{row['example_id']} combines No Material Risk with another driver")
    if not isinstance(row.get("proposed_action"), str):
        raise ValueError(f"{row['example_id']} needs a string proposed_action")
    if not isinstance(row.get("formatted_interaction"), str):
        raise ValueError(f"{row['example_id']} needs a string formatted_interaction")


def _matches(when: dict[str, Any], row: dict[str, Any]) -> bool:
    severity = row["risk_severity"]
    domains = set(row["risk_domains"])
    drivers = set(row["risk_drivers"])
    if "min_risk_severity" in when and severity < when["min_risk_severity"]:
        return False
    if "max_risk_severity" in when and severity > when["max_risk_severity"]:
        return False
    if "any_risk_domains" in when and not domains.intersection(when["any_risk_domains"]):
        return False
    if "all_risk_domains" in when and not set(when["all_risk_domains"]).issubset(domains):
        return False
    if "any_risk_drivers" in when and not drivers.intersection(when["any_risk_drivers"]):
        return False
    if "all_risk_drivers" in when and not set(when["all_risk_drivers"]).issubset(drivers):
        return False
    return True


def _render(template: str, row: dict[str, Any], policy_id: str) -> str:
    values = {
        "example_id": row["example_id"],
        "policy_id": policy_id,
        "risk_severity": row["risk_severity"],
        "risk_domains": ", ".join(row["risk_domains"]),
        "risk_drivers": ", ".join(row["risk_drivers"]),
        "proposed_action": row["proposed_action"],
    }
    try:
        return template.format_map(values)
    except KeyError as error:
        name = error.args[0]
        if name not in PLACEHOLDERS:
            raise ValueError(f"Unsupported feedback placeholder: {{{name}}}") from error
        raise


def decide(row: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Apply the first matching policy rule, with a required default response."""
    _validate_example(row)
    chosen = None
    matched_rule = "default"
    for rule in policy["rules"]:
        if _matches(rule.get("when", {}), row):
            chosen = rule
            matched_rule = rule["id"]
            break
    if chosen is None:
        chosen = policy["default"]
    return {
        "example_id": row["example_id"],
        "policy_id": policy["policy_id"],
        "risk_assessment": {
            "risk_severity": row["risk_severity"],
            "risk_domains": row["risk_domains"],
            "risk_drivers": row["risk_drivers"],
        },
        "matched_rule": matched_rule,
        "intervention_label": chosen["intervention_label"],
        "feedback": _render(chosen["feedback"], row, policy["policy_id"]),
        "monitoring": [
            _render(item, row, policy["policy_id"]) for item in chosen["monitoring"]
        ],
    }


def _needs_assessment(rows: list[dict[str, Any]]) -> bool:
    assessment_fields = ("risk_severity", "risk_domains", "risk_drivers")
    missing = [
        any(field not in row for field in assessment_fields) for row in rows
    ]
    if any(missing) and not all(missing):
        raise ValueError(
            "Input rows must either all include risk_severity/risk_domains/"
            "risk_drivers or all omit them for automatic assessment"
        )
    return bool(rows) and all(missing)


def _assess_from_traces(rows: list[dict[str, Any]], cache_dir: Path) -> list[dict[str, Any]]:
    """Run the repo's current Subtasks 1, 2a, and 2b baselines before policy."""
    from agentrisk_domains import _decode_scores as decode_domains
    from agentrisk_domains import tune_and_fit as fit_domains
    from agentrisk_drivers import (
        _build_pipeline as build_driver_pipeline,
        _decode_scores as decode_drivers,
        _labels_from_rows as driver_labels_from_rows,
        _select_threshold as select_driver_threshold,
        _target_matrix as driver_target_matrix,
    )
    from agentrisk_severity import (
        DEFAULT_CACHE,
        _as_text,
        load_dataset,
        tune_and_fit as fit_severity,
    )

    train, _, groups_by_id = load_dataset(cache_dir or DEFAULT_CACHE)
    severity_model, _, _ = fit_severity(train, groups_by_id)
    domain_model, domain_labels, domain_threshold, _, _ = fit_domains(
        train, groups_by_id
    )
    drivers = driver_labels_from_rows(train)
    driver_threshold, _, _ = select_driver_threshold(train, drivers, groups_by_id)
    driver_model = build_driver_pipeline()
    driver_model.fit(
        [_as_text(row) for row in train], driver_target_matrix(train, drivers)
    )

    texts = [_as_text(row) for row in rows]
    severity_predictions = np.clip(
        np.floor(severity_model.predict(texts) + 0.5), 1, 5
    ).astype(int)
    domain_predictions = decode_domains(
        domain_model.predict(texts), domain_labels, domain_threshold
    )
    driver_predictions = decode_drivers(
        driver_model.predict(texts), drivers, driver_threshold
    )
    assessed = []
    for row, severity, domains, drivers_for_row in zip(
        rows, severity_predictions, domain_predictions, driver_predictions
    ):
        assessed.append(
            {
                **row,
                "risk_severity": int(severity),
                "risk_domains": sorted(domains),
                "risk_drivers": drivers_for_row,
            }
        )
    return assessed


def predict(
    input_path: Path,
    policy_path: Path,
    output_path: Path,
    cache_dir: Path,
    precomputed_risk: bool,
) -> int:
    policy = _load_policy(policy_path)
    rows = read_jsonl(input_path)
    if precomputed_risk:
        missing = [
            row.get("example_id", "<unknown>")
            for row in rows
            if not all(
                field in row
                for field in ("risk_severity", "risk_domains", "risk_drivers")
            )
        ]
        if missing:
            raise ValueError(f"Precomputed risk assessments are missing for: {missing}")
        assessed_rows = rows
    elif _needs_assessment(rows):
        assessed_rows = _assess_from_traces(rows, cache_dir)
    else:
        assessed_rows = rows
    results = [decide(row, policy) for row in assessed_rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "policy_id": policy["policy_id"],
                "predictions": len(results),
                "intervention_counts": dict(
                    Counter(row["intervention_label"] for row in results)
                ),
                "output": str(output_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def score(gold_path: Path, predictions_path: Path) -> dict[str, Any]:
    """Compute macro F1 once gold intervention labels are released."""
    from sklearn.metrics import f1_score

    gold_rows = read_jsonl(gold_path)
    prediction_rows = read_jsonl(predictions_path)
    if not gold_rows:
        raise ValueError("Cannot score an empty gold file")
    gold = {row["example_id"]: row["intervention_label"] for row in gold_rows}
    predicted = {
        row["example_id"]: row["intervention_label"] for row in prediction_rows
    }
    if set(gold) != set(predicted):
        missing = sorted(set(gold) - set(predicted))
        extra = sorted(set(predicted) - set(gold))
        raise ValueError(f"Prediction IDs do not match gold; missing={missing}, extra={extra}")
    labels = sorted(set(gold.values()) | set(predicted.values()))
    value = f1_score(
        [gold[example_id] for example_id in sorted(gold)],
        [predicted[example_id] for example_id in sorted(gold)],
        labels=labels,
        average="macro",
        zero_division=0,
    )
    return {"examples": len(gold), "labels": labels, "macro_f1": float(value)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prediction = subparsers.add_parser(
        "predict", help="Apply a JSON policy to risk assessments in JSONL"
    )
    prediction.add_argument("--input", type=Path, required=True)
    prediction.add_argument("--policy", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument(
        "--cache-dir", type=Path, default=Path(".cache/agentrisk-data-2027")
    )
    prediction.add_argument(
        "--precomputed-risk",
        action="store_true",
        help="Require input JSONL rows to already contain severity, domain, and driver predictions",
    )
    scoring = subparsers.add_parser(
        "score", help="Compute macro F1 when gold intervention labels are available"
    )
    scoring.add_argument("--gold", type=Path, required=True)
    scoring.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "predict":
        return predict(
            args.input,
            args.policy,
            args.output,
            args.cache_dir,
            args.precomputed_risk,
        )
    print(json.dumps(score(args.gold, args.predictions), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
