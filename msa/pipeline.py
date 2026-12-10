"""Staged model synthesis from Wong et al. (2025)."""

from __future__ import annotations

import json
import random
import traceback
from pathlib import Path

from msa.evaluate import correct, decide, item_path, p_yes
from msa.items import render_scenario
from msa.llm import LLM
from msa.prompts import (
    extract_informal,
    extract_model_code,
    extract_parse,
    informal_prompt,
    load_examples,
    load_system_prompt,
    PROGRAM_SYNTAX_REMINDER,
    model_prompt,
    parse_score,
    parsing_prompt,
    score_informal_prompt,
    score_parse_prompt,
)
from msa.webppl_runner import InferenceFailure, run_model


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    temporary.replace(path)


def _complete(llm: LLM, system: str | None, user: str, temperature: float, max_tokens: int) -> str:
    return llm.complete(system, user, temperature, max_tokens).text


def synthesize_participant(
    llm: LLM,
    item: dict,
    participant: int,
    examples: dict,
    system_prompt: str,
    k_informal: int,
    k_program: int,
    samples: int,
    seed: int,
) -> dict:
    rng = random.Random(seed + participant * 1009)
    scenario = render_scenario(item)
    record = {
        "item_id": item["id"],
        "maxim": item["maxim"],
        "participant": participant,
        "gold": item["gold"],
    }

    parse = ""
    parse_raw = ""
    for _ in range(3):
        parse_raw = _complete(
            llm,
            system_prompt,
            parsing_prompt(scenario, examples, rng),
            temperature=0.2,
            max_tokens=1200,
        )
        parse = extract_parse(parse_raw)
        if "condition(" in parse or "Query" in parse:
            break
    record["parse"] = parse

    candidates = []
    for _ in range(k_informal):
        raw = _complete(
            llm,
            system_prompt,
            informal_prompt(scenario, parse, examples, rng),
            temperature=0.5,
            max_tokens=1800,
        )
        informal = extract_informal(raw)
        grade_raw = _complete(
            llm,
            None,
            score_informal_prompt(informal),
            temperature=0.0,
            max_tokens=300,
        )
        candidates.append({
            "informal": informal,
            "score": parse_score(grade_raw),
            "grade_raw": grade_raw,
        })
    candidates.sort(key=lambda row: row["score"], reverse=True)
    best = candidates[0]
    record["informal_scores"] = [row["score"] for row in candidates]
    record["informal"] = best["informal"]

    program, attempts, posterior = _sample_program(
        llm, scenario, parse, best["informal"], examples, rng, k_program, samples,
    )
    record["program_attempts"] = attempts
    record["program"] = program
    _record_posterior(record, posterior, item, samples)
    return record


def _sample_program(
    llm: LLM,
    scenario: str,
    parse: str,
    informal: str,
    examples: dict,
    rng: random.Random,
    k_program: int,
    samples: int,
    repair: tuple[str, str] | None = None,
) -> tuple[str, list[dict], list[dict] | None]:
    """
    Sample programs until one runs.
    After a failure, the next sample sees the error.
    """
    attempts = []
    posterior = None
    program = ""
    for attempt in range(k_program):
        raw = _complete(
            llm,
            PROGRAM_SYNTAX_REMINDER,
            model_prompt(scenario, parse, informal, examples, rng, repair=repair),
            temperature=0.2,
            max_tokens=4096,
        )
        program = extract_model_code(raw)
        try:
            posterior = run_model(program, samples=samples)
            attempts.append({"ok": True, "attempt": attempt})
            break
        except InferenceFailure as error:
            message = str(error)
            attempts.append({"ok": False, "attempt": attempt, "error": message})
            posterior = None
            repair = (program, message)
    return program, attempts, posterior


def _record_posterior(record: dict, posterior: list[dict] | None, item: dict, samples: int) -> None:
    if posterior is None:
        record["error"] = "no executable program"
        record["p_yes"] = None
        record["prediction"] = None
        record["correct"] = False
        record.pop("posterior", None)
        record.pop("n_samples", None)
        return
    probability = p_yes(posterior)
    prediction = decide(probability)
    record.pop("error", None)
    record["posterior"] = posterior
    record["p_yes"] = probability
    record["n_samples"] = samples
    record["prediction"] = prediction
    record["correct"] = correct(prediction, item["gold"]) if probability is not None else False
    if probability is None:
        record["error"] = "posterior was not a yes/no distribution"


def _needs_program_repair(record: dict) -> bool:
    return (
        record.get("p_yes") is None
        and record.get("error") == "no executable program"
        and not record.get("program_repaired")
        and bool(record.get("parse"))
        and bool(record.get("informal"))
    )


def _repair_program(
    llm: LLM,
    item: dict,
    record: dict,
    examples: dict,
    k_program: int,
    samples: int,
    seed: int,
) -> dict:
    """Sample new programs for an item whose first batch of four samples never ran."""
    participant = record.get("participant", 0)
    rng = random.Random(seed + participant * 1009 + 17)
    scenario = render_scenario(item)
    program = record.get("program") or ""
    message = ""
    if program:
        try:
            posterior = run_model(program, samples=samples)
        except InferenceFailure as error:
            message = str(error)
            posterior = None
        else:
            _record_posterior(record, posterior, item, samples)
            record["program_repaired"] = True
            return record
    if not message:
        for attempt in reversed(record.get("program_attempts") or []):
            if attempt.get("error"):
                message = attempt["error"]
                break
    repair = (program, message) if program and message else None
    new_program, attempts, posterior = _sample_program(
        llm,
        scenario,
        record["parse"],
        record["informal"],
        examples,
        rng,
        k_program,
        samples,
        repair=repair,
    )
    record["program_attempts"] = list(record.get("program_attempts") or []) + attempts
    record["program"] = new_program
    record["program_repaired"] = True
    _record_posterior(record, posterior, item, samples)
    return record


def run(
    llm: LLM,
    items: list[dict],
    results_dir: Path,
    k_informal: int = 8,
    k_program: int = 4,
    samples: int = 500,
    seed: int = 0,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    examples = load_examples()
    system_prompt = load_system_prompt()

    for item in items:
        path = item_path(results_dir, item["id"])
        if path.exists():
            existing = json.loads(path.read_text())
            if _needs_program_repair(existing):
                print(f"repair {item['id']}", flush=True)
                existing = _repair_program(
                    llm, item, existing, examples,
                    k_program, samples, seed,
                )
                _write(path, existing)
                print(
                    f"  -> P(yes)={existing.get('p_yes')} prediction={existing.get('prediction')} gold={item['gold']}",
                    flush=True,
                )
            else:
                print(f"resume {item['id']}", flush=True)
            continue
        print(f"run {item['id']}", flush=True)
        try:
            row = synthesize_participant(
                llm, item, 0, examples, system_prompt,
                k_informal, k_program, samples, seed,
            )
        except Exception as error:
            row = {
                "item_id": item["id"],
                "maxim": item["maxim"],
                "participant": 0,
                "gold": item["gold"],
                "error": str(error),
                "traceback": traceback.format_exc(),
                "p_yes": None,
                "prediction": None,
                "correct": False,
            }
        _write(path, row)
        status = row.get("prediction")
        print(
            f"  -> P(yes)={row.get('p_yes')} prediction={status} gold={item['gold']}",
            flush=True,
        )
