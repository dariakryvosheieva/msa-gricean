"""Turn a posterior into a yes/no decision, and compare it with people."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path


YES = {"yes", "y", "true", "1"}
NO = {"no", "n", "false", "0"}


def unwrap(value):
    if isinstance(value, dict):
        if "query1" in value:
            return value["query1"]
        if len(value) == 1:
            return next(iter(value.values()))
    return value


def _as_unit(answer):
    """Map one posterior atom to a number in [0, 1], or None if it is not a yes-no."""
    if isinstance(answer, bool):
        return 1.0 if answer else 0.0
    if isinstance(answer, str):
        token = answer.strip().lower()
        if token in YES:
            return 1.0
        if token in NO:
            return 0.0
        return None
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        number = float(answer)
        if number in (0.0, 1.0):
            return number
        if 0.0 <= number <= 1.0:
            return number
        if 0.0 <= number <= 100.0:
            return number / 100.0
    return None


def p_yes(rows: list[dict]) -> float | None:
    weights = []
    units = []
    for row in rows:
        unit = _as_unit(unwrap(row.get("value")))
        if unit is None:
            continue
        weights.append(float(row.get("prob", 0.0)))
        units.append(unit)
    total = sum(weights)
    if total <= 0 or not units:
        return None
    return sum(w * u for w, u in zip(weights, units)) / total


def decide(probability: float | None) -> str | None:
    """Yes when the rate is above 0.5, and no when it is 0.5 or below."""
    if probability is None:
        return None
    return "yes" if probability > 0.5 else "no"


def correct(prediction: str, gold: str) -> bool:
    return prediction == gold


def _norm_answer(text: str) -> str | None:
    token = text.strip().lower()
    if token in YES:
        return "yes"
    if token in NO:
        return "no"
    return None


def load_human_responses(path: Path, items: list[dict]) -> list[dict]:
    """Read the subject sheet used in results/responses.csv."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    lowered = {name.lower().strip(): name for name in fieldnames}
    question_columns = []
    for item in items:
        for name in fieldnames:
            if item["question"].strip().lower() in name.strip().lower():
                question_columns.append((name, item["id"]))
                break
    if not question_columns:
        raise ValueError(
            "Could not match this CSV to the items. Each column header should "
            "contain one item's question, as in results/responses.csv."
        )
    who_key = lowered.get("timestamp")
    parsed = []
    for index, row in enumerate(rows):
        who = row.get(who_key, "").strip() if who_key else ""
        who = who or f"row-{index + 1}"
        for column, item_id in question_columns:
            answer = _norm_answer(row.get(column, "") or "")
            if answer is None:
                continue
            parsed.append({"participant_id": who, "item_id": item_id, "answer": answer})
    return parsed


def _model_rate(row: dict) -> tuple[float, str] | None:
    """Probability when the item has p_yes, otherwise the yes/no label."""
    if "p_yes" in row:
        probability = row.get("p_yes")
        if probability is None:
            return None
        return float(probability), "probability"
    prediction = row.get("prediction")
    if prediction == "yes":
        return 1.0, "label"
    if prediction == "no":
        return 0.0, "label"
    return None


def human_agreement(responses: list[dict], item_results: list[dict]) -> dict:
    """
    Agreement between people and a saved run.

    Answer and majority agreement use the yes/no decision.
    Pearson r and Wasserstein distance use p_yes when that field is present,
    and the yes/no label (yes = 1, no = 0) when it is not.
    """
    scored = []
    for row in item_results:
        rate = _model_rate(row)
        if rate is None:
            continue
        scored.append((row, rate[0], rate[1]))
    by_id = {row["item_id"]: (row, rate, kind) for row, rate, kind in scored}
    usable = [row for row in responses if row["item_id"] in by_id]
    if not usable:
        return {"n_responses": 0, "error": "no responses matched an item in this run"}

    decisions_match = 0
    for row in usable:
        if row["answer"] == by_id[row["item_id"]][0]["prediction"]:
            decisions_match += 1

    per_item = []
    humans_by_item = defaultdict(list)
    for row in usable:
        humans_by_item[row["item_id"]].append(row["answer"])
    human_rates = []
    model_rates = []
    for item_id, answers in sorted(humans_by_item.items()):
        item, model_rate, kind = by_id[item_id]
        human_p = sum(answer == "yes" for answer in answers) / len(answers)
        human_rates.append(human_p)
        model_rates.append(model_rate)
        majority = "yes" if human_p > 0.5 else "no"
        per_item.append({
            "item_id": item_id,
            "maxim": item["maxim"],
            "n": len(answers),
            "comparison": kind,
            "human_p_yes": human_p,
            "model_rate": model_rate,
            "human_majority": majority,
            "model_prediction": item["prediction"],
            "majority_matches_model": majority == item["prediction"],
            "majority_matches_gold": majority == item["gold"],
            "wasserstein": abs(human_p - model_rate),
        })

    kinds = {row["comparison"] for row in per_item}
    comparison = kinds.pop() if len(kinds) == 1 else "mixed"
    return {
        "comparison": comparison,
        "n_responses": len(usable),
        "n_participants": len({row["participant_id"] for row in usable}),
        "n_items": len(per_item),
        "response_agreement": decisions_match / len(usable),
        "majority_agreement": (
            sum(1 for row in per_item if row["majority_matches_model"]) / len(per_item)
        ),
        "pearson_r": _pearson(human_rates, model_rates),
        "mean_wasserstein": sum(row["wasserstein"] for row in per_item) / len(per_item),
        "per_item": per_item,
    }


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


_RUN_FILES = {"config.json", "summary.json", "human_agreement.json"}


def item_path(results_dir: Path, item_id: str) -> Path:
    return results_dir / f"{item_id}.json"


def load_run_items(results_dir: Path) -> list[dict]:
    """Read every item file in a results directory."""
    paths = sorted(
        path for path in results_dir.glob("*.json") if path.name not in _RUN_FILES
    )
    if not paths:
        raise FileNotFoundError(f"no item results in {results_dir}")
    return [json.loads(path.read_text()) for path in paths]
