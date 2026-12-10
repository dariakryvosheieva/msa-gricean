"""Command line for synthesis and human agreement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msa.evaluate import human_agreement, load_human_responses, load_run_items
from msa.items import DEFAULT_ITEMS, load_items
from msa.llm import make_llm
from msa.pipeline import run
from msa.webppl_runner import run_model


def results_dir(model: str, *, direct: bool = False) -> Path:
    """Construct the name of the results directory for this experiment."""
    name = model.strip().replace("/", "--")
    if direct:
        name += "-direct"
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise SystemExit(f"model name cannot be used as a results path: {model!r}")
    return Path("results") / name


def _cmd_run(args: argparse.Namespace) -> None:
    catalog = load_items(args.items)
    items = catalog
    if args.items_to_run:
        wanted = set(args.items_to_run.split(","))
        items = [item for item in catalog if item["id"] in wanted]
        if not items:
            raise SystemExit(f"no items matched {args.items_to_run}")
    llm = make_llm(args.backend, args.model)
    run(
        llm,
        items,
        results_dir(args.model),
        k_informal=args.k_informal,
        k_program=args.k_program,
        samples=args.samples,
        seed=args.seed,
    )


def _cmd_score_humans(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    responses = load_human_responses(Path(args.responses), items)
    directory = Path(args.results)
    run_items = load_run_items(directory)
    report = human_agreement(responses, run_items)
    out = directory / "human_agreement.json"
    out.write_text(json.dumps(report, indent=2))
    if report.get("error"):
        print(report["error"])
        return
    print(
        f"{report['n_participants']} participants, {report['n_responses']} answers, "
        f"{report['n_items']} items."
    )
    print(f"Answer-level agreement with the model: {report['response_agreement']:.0%}")
    print(f"Majority-vote agreement with the model: {report['majority_agreement']:.0%}")
    pearson = report["pearson_r"]
    pearson_text = "n/a" if pearson is None else f"{pearson:.2f}"
    if report.get("comparison") == "label":
        rate_name = "the model label"
    elif report.get("comparison") == "mixed":
        rate_name = "the model rate"
    else:
        rate_name = "model P(yes)"
    print(f"Pearson r of human yes-rate and {rate_name}: {pearson_text}")
    print(f"Mean |human yes-rate - {rate_name}|: {report['mean_wasserstein']:.2f}")
    print(f"wrote {out}")


def _cmd_direct(args: argparse.Namespace) -> None:
    from msa.direct import run_direct

    items = load_items(args.items)
    if args.items_to_run:
        wanted = set(args.items_to_run.split(","))
        items = [item for item in items if item["id"] in wanted]
        if not items:
            raise SystemExit(f"no items matched {args.items_to_run}")
    llm = make_llm(args.backend, args.model)
    run_direct(llm, items, results_dir(args.model, direct=True))


def _cmd_selftest(_args: argparse.Namespace) -> None:
    items = load_items(DEFAULT_ITEMS)
    from msa.prompts import load_examples, parsing_prompt
    import random
    from msa.items import render_scenario

    examples = load_examples()
    prompt = parsing_prompt(render_scenario(items[0]), examples, random.Random(0))
    if "<START_SCENARIO>" not in prompt or "Some problems were easy" not in prompt:
        raise SystemExit("parse prompt did not include the scenario")
    if "<END_LANGUAGE_TO_WEBPPL_CODE>" not in prompt:
        raise SystemExit("parse prompt did not include a few-shot parse")

    rows = run_model(
        """
var model = function() {
  var allows = flip(0.5);
  condition(allows);
  return {query1: allows};
};
""".strip(),
        samples=40,
        timeout=60,
    )
    from msa.evaluate import p_yes
    probability = p_yes(rows)
    if probability is None or probability < 0.99:
        raise SystemExit(f"expected a conditioned posterior near 1, got {probability} from {rows}")

    from msa.prompts import parse_score
    if parse_score("I would give this a rating of 8 because it is close.") != 8:
        raise SystemExit("score parser failed")

    print(f"selftest ok ({len(items)} items, webppl posterior {probability:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="MSA for Gricean implicature")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="synthesize a model for each item and infer")
    run_parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    run_parser.add_argument("--backend", choices=("openai", "transformers"), default="openai")
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--k-informal", type=int, default=8)
    run_parser.add_argument("--k-program", type=int, default=4)
    run_parser.add_argument("--samples", type=int, default=500)
    run_parser.add_argument("--seed", type=int, default=0)
    run_parser.add_argument(
        "--items-to-run",
        default="",
        help="comma-separated ids of the items to run; omit to run every item",
    )
    run_parser.set_defaults(func=_cmd_run)

    score = sub.add_parser("score-humans", help="compare a response CSV to a saved run")
    score.add_argument("--responses", type=Path, required=True)
    score.add_argument("--results", type=Path, required=True)
    score.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    score.set_defaults(func=_cmd_score_humans)

    direct = sub.add_parser("direct", help="answer each question yes/no, with no WebPPL and no few-shot")
    direct.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    direct.add_argument("--backend", choices=("openai", "transformers"), default="transformers")
    direct.add_argument("--model", default="Qwen/Qwen3-Coder-Next-FP8")
    direct.add_argument(
        "--items-to-run",
        default="",
        help="comma-separated ids of the items to run; omit to run every item",
    )
    direct.set_defaults(func=_cmd_direct)

    test = sub.add_parser("selftest", help="check items, prompts, and WebPPL")
    test.set_defaults(func=_cmd_selftest)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
