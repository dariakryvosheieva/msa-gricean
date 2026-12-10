"""Paired comparisons of MSA against direct, and of one model against another."""

from __future__ import annotations

import math
import random

from msa.evaluate import _pearson


MSA = "msa"
DIRECT = "direct"
# Item scores that are averaged. Pearson r is handled on its own.
_ITEM_METRICS = ("majority_agreement", "response_agreement", "mean_wasserstein")
_EFFECTS = ("architecture", "model", "interaction")


def sign_flip_p(values: list[float]) -> float:
    """
    Two-sided exact p for a mean of paired contrasts.
    """
    active = [value for value in values if abs(value) > 1e-12]
    if not active:
        return 1.0
    observed = abs(math.fsum(active))
    n_extreme = 0
    total = 1 << len(active)
    for mask in range(total):
        signed = 0.0
        for index, value in enumerate(active):
            signed += value if mask & (1 << index) else -value
        if abs(signed) + 1e-9 >= observed:
            n_extreme += 1
    return n_extreme / total


def compare_scores(
    tables: dict[tuple[str, str], list[dict]],
    *,
    model_a: str,
    model_b: str,
    n_bootstrap: int = 10000,
    n_permutations: int = 10000,
    seed: int = 0,
) -> dict:
    """
    Test the two main effects, and the architecture-by-model interaction.
    """
    if n_bootstrap < 1 or n_permutations < 1:
        raise ValueError("bootstrap and permutation counts must be positive")
    rows = _align(tables, model_a, model_b)
    n = len(rows)
    if n > 20:
        raise ValueError(f"exact sign-flip supports at most 20 items, found {n}")
    contrasts = {
        metric: _item_contrasts(rows, metric, model_a, model_b) for metric in _ITEM_METRICS
    }
    series = _rate_series(rows, model_a, model_b)
    observed = _z_effects(*_base_columns(series))
    if observed is None:
        raise ValueError("Pearson r is undefined for one of the four runs")
    observed_z, observed_r = observed

    rng = random.Random(seed)
    item_samples = {metric: {effect: [] for effect in _EFFECTS} for metric in _ITEM_METRICS}
    pearson_samples = {effect: [] for effect in _EFFECTS}
    pearson_valid = 0
    for _ in range(n_bootstrap):
        indexes = [rng.randrange(n) for _ in range(n)]
        for metric in _ITEM_METRICS:
            for effect in _EFFECTS:
                drawn = (contrasts[metric][effect][index] for index in indexes)
                item_samples[metric][effect].append(math.fsum(drawn) / n)
        resampled = _z_effects(*_base_columns([series[index] for index in indexes]))
        if resampled is None:
            continue
        pearson_valid += 1
        for effect, value in zip(_EFFECTS, resampled[0]):
            pearson_samples[effect].append(value)

    arch_p, arch_valid = _shuffle_p(
        series, rng, n_permutations, observed_z, kind="architecture"
    )
    model_p, model_valid = _shuffle_p(
        series, rng, n_permutations, observed_z, kind="model"
    )

    metrics = {}
    for metric in _ITEM_METRICS:
        metrics[metric] = _item_metric_block(
            rows, metric, model_a, model_b, contrasts[metric], item_samples[metric]
        )
    metrics["pearson_r"] = _pearson_block(
        model_a,
        model_b,
        observed_r,
        observed_z,
        pearson_samples,
        arch_p,
        model_p,
        arch_valid,
        model_valid,
        pearson_valid,
    )
    return {
        "n_items": n,
        "item_ids": [row["item_id"] for row in rows],
        "model_a": model_a,
        "model_b": model_b,
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "n_permutations": n_permutations,
        "contrasts": {
            "architecture": "MSA minus direct, averaged across the two models",
            "model": f"{model_a} minus {model_b}, averaged across MSA and direct",
            "interaction": (
                f"(MSA minus direct for {model_a}) minus "
                f"(MSA minus direct for {model_b})"
            ),
        },
        "metrics": metrics,
    }


def _align(
    tables: dict[tuple[str, str], list[dict]], model_a: str, model_b: str
) -> list[dict]:
    keys = ((MSA, model_a), (DIRECT, model_a), (MSA, model_b), (DIRECT, model_b))
    missing = [key for key in keys if key not in tables]
    if missing:
        raise ValueError(f"missing runs: {missing}")
    indexed = {key: _index_items(tables[key]) for key in keys}
    id_sets = [set(indexed[key]) for key in keys]
    if any(found != id_sets[0] for found in id_sets[1:]):
        raise ValueError("the four runs do not contain the same items")
    rows = []
    for item_id in sorted(id_sets[0]):
        cells = {key: indexed[key][item_id] for key in keys}
        humans = [cell["human_p_yes"] for cell in cells.values()]
        if max(humans) - min(humans) > 1e-9:
            raise ValueError(f"human yes-rates differ across runs for {item_id}")
        rows.append({"item_id": item_id, "cells": cells})
    if not rows:
        raise ValueError("no items to compare")
    return rows


def _index_items(per_item: list[dict]) -> dict[str, dict]:
    indexed = {}
    for row in per_item:
        prediction = row["model_prediction"]
        human_p = float(row["human_p_yes"])
        if prediction == "yes":
            answer_agreement = human_p
        elif prediction == "no":
            answer_agreement = 1.0 - human_p
        else:
            raise ValueError(f"{row['item_id']} has prediction {prediction!r}")
        indexed[row["item_id"]] = {
            "human_p_yes": human_p,
            "model_rate": float(row["model_rate"]),
            "majority_agreement": 1.0 if row["majority_matches_model"] else 0.0,
            "response_agreement": answer_agreement,
            "mean_wasserstein": float(row["wasserstein"]),
        }
    return indexed


def _item_contrasts(
    rows: list[dict], metric: str, model_a: str, model_b: str
) -> dict[str, list[float]]:
    architecture, model, interaction = [], [], []
    for row in rows:
        cells = row["cells"]
        msa_a = cells[(MSA, model_a)][metric]
        direct_a = cells[(DIRECT, model_a)][metric]
        msa_b = cells[(MSA, model_b)][metric]
        direct_b = cells[(DIRECT, model_b)][metric]
        gap_a = msa_a - direct_a
        gap_b = msa_b - direct_b
        architecture.append(0.5 * (gap_a + gap_b))
        model.append(0.5 * ((msa_a - msa_b) + (direct_a - direct_b)))
        interaction.append(gap_a - gap_b)
    return {"architecture": architecture, "model": model, "interaction": interaction}


def _rate_series(rows: list[dict], model_a: str, model_b: str) -> list[tuple]:
    series = []
    for row in rows:
        cells = row["cells"]
        series.append((
            cells[(MSA, model_a)]["human_p_yes"],
            cells[(MSA, model_a)]["model_rate"],
            cells[(DIRECT, model_a)]["model_rate"],
            cells[(MSA, model_b)]["model_rate"],
            cells[(DIRECT, model_b)]["model_rate"],
        ))
    return series


def _base_columns(series: list[tuple]) -> tuple[list[float], list[list[float]]]:
    human = []
    columns = [[], [], [], []]
    for human_p, msa_a, direct_a, msa_b, direct_b in series:
        human.append(human_p)
        columns[0].append(msa_a)
        columns[1].append(direct_a)
        columns[2].append(msa_b)
        columns[3].append(direct_b)
    return human, columns


def _fisher(correlation: float) -> float:
    clipped = min(max(correlation, -1 + 1e-6), 1 - 1e-6)
    return math.atanh(clipped)


def _effects_from_z(z: list[float]) -> tuple[float, float, float]:
    architecture = 0.5 * (z[0] + z[2]) - 0.5 * (z[1] + z[3])
    model = 0.5 * (z[0] + z[1]) - 0.5 * (z[2] + z[3])
    interaction = (z[0] - z[1]) - (z[2] - z[3])
    return architecture, model, interaction


def _z_effects(
    human: list[float], columns: list[list[float]]
) -> tuple[tuple[float, float, float], list[float]] | None:
    correlations = []
    transformed = []
    for rates in columns:
        correlation = _pearson(human, rates)
        if correlation is None:
            return None
        correlations.append(correlation)
        transformed.append(_fisher(correlation))
    return _effects_from_z(transformed), correlations


def _shuffle_once(series: list[tuple], rng: random.Random, kind: str):
    columns = [[], [], [], []]
    human = []
    for human_p, msa_a, direct_a, msa_b, direct_b in series:
        human.append(human_p)
        if kind == "architecture":
            if rng.randrange(2):
                msa_a, direct_a = direct_a, msa_a
            if rng.randrange(2):
                msa_b, direct_b = direct_b, msa_b
        elif kind == "model":
            if rng.randrange(2):
                msa_a, msa_b = msa_b, msa_a
            if rng.randrange(2):
                direct_a, direct_b = direct_b, direct_a
        else:
            raise ValueError(kind)
        columns[0].append(msa_a)
        columns[1].append(direct_a)
        columns[2].append(msa_b)
        columns[3].append(direct_b)
    return _z_effects(human, columns)


def _shuffle_p(series, rng, n_permutations, observed_z, *, kind: str):
    """
    Label-shuffle p for one Pearson main effect.

    Architecture shuffles exchange MSA and direct within each item and model.
    Model shuffles exchange the two models within each item and architecture.
    """
    index = 0 if kind == "architecture" else 1
    hits = 0
    valid = 0
    for _ in range(n_permutations):
        got = _shuffle_once(series, rng, kind)
        if got is None:
            continue
        effects, _correlations = got
        valid += 1
        if abs(effects[index]) + 1e-12 >= abs(observed_z[index]):
            hits += 1
    if valid == 0:
        return None, 0
    return (hits + 1) / (valid + 1), valid


def _percentile(sorted_values: list[float], probability: float) -> float:
    last = len(sorted_values) - 1
    if last < 0:
        raise ValueError("no bootstrap samples")
    position = last * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _interval(samples: list[float]) -> tuple[float, float]:
    ordered = sorted(samples)
    return _percentile(ordered, 0.025), _percentile(ordered, 0.975)


def _effect_record(values: list[float], samples: list[float], *, method: str) -> dict:
    low, high = _interval(samples)
    return {
        "estimate": math.fsum(values) / len(values),
        "ci_low": low,
        "ci_high": high,
        "p": sign_flip_p(values),
        "p_method": method,
        "n_nonzero": sum(1 for value in values if abs(value) > 1e-12),
    }


def _item_metric_block(rows, metric, model_a, model_b, contrasts, samples) -> dict:
    block = {"cells": _cells(rows, metric, model_a, model_b)}
    for effect in _EFFECTS:
        block[effect] = _effect_record(
            contrasts[effect], samples[effect], method="sign-flip"
        )
    return block


def _pearson_block(
    model_a,
    model_b,
    correlations,
    observed_z,
    samples,
    arch_p,
    model_p,
    arch_valid,
    model_valid,
    n_bootstrap_valid,
) -> dict:
    cells = {
        MSA: {model_a: correlations[0], model_b: correlations[2]},
        DIRECT: {model_a: correlations[1], model_b: correlations[3]},
    }
    block = {"scale": "fisher_z", "n_bootstrap_valid": n_bootstrap_valid, "cells": cells}
    shuffle = {
        "architecture": (arch_p, arch_valid),
        "model": (model_p, model_valid),
    }
    for index, effect in enumerate(_EFFECTS):
        low, high = _interval(samples[effect])
        record = {
            "estimate": observed_z[index],
            "ci_low": low,
            "ci_high": high,
        }
        if effect == "interaction":
            record["p"] = None
            record["p_method"] = None
        else:
            p_value, valid = shuffle[effect]
            record["p"] = p_value
            record["p_method"] = "label-shuffle"
            record["n_valid_permutations"] = valid
        block[effect] = record
    return block


def _cells(rows, metric, model_a, model_b) -> dict:
    def mean(architecture, model):
        total = math.fsum(row["cells"][(architecture, model)][metric] for row in rows)
        return total / len(rows)

    return {
        MSA: {model_a: mean(MSA, model_a), model_b: mean(MSA, model_b)},
        DIRECT: {model_a: mean(DIRECT, model_a), model_b: mean(DIRECT, model_b)},
    }


def _check() -> None:
    if sign_flip_p([1, 1, 1, 1]) != 2 / 16:
        raise RuntimeError("sign-flip test failed on four positive contrasts")
    if sign_flip_p([0.0, 0.0, 0.0]) != 1:
        raise RuntimeError("sign-flip test failed on zeros")
    if sign_flip_p([0.0, 2.0]) != 1:
        raise RuntimeError("sign-flip test failed on a single nonzero contrast")
    gaps = _item_contrasts(
        [
            {
                "item_id": "x",
                "cells": {
                    (MSA, "A"): {"score": 1.0},
                    (DIRECT, "A"): {"score": 0.0},
                    (MSA, "B"): {"score": 1.0},
                    (DIRECT, "B"): {"score": 1.0},
                },
            }
        ],
        "score",
        "A",
        "B",
    )
    if gaps["architecture"] != [0.5] or gaps["model"] != [-0.5] or gaps["interaction"] != [1.0]:
        raise RuntimeError(f"contrast coding failed: {gaps}")
    z = _effects_from_z([0.8, 0.2, 0.5, 0.4])
    if z != (0.5 * (0.8 + 0.5) - 0.5 * (0.2 + 0.4), 0.5 * (0.8 + 0.2) - 0.5 * (0.5 + 0.4), (0.8 - 0.2) - (0.5 - 0.4)):
        raise RuntimeError(f"Fisher-z contrast coding failed: {z}")


_check()
