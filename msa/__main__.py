"""Command line for synthesis and human agreement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from msa.compare import compare_scores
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


def _cmd_compare(args: argparse.Namespace) -> None:
    items = load_items(args.items)
    responses = load_human_responses(Path(args.responses), items)
    catalog_ids = {item["id"] for item in items}
    keys = (
        ("msa", args.model_a),
        ("direct", args.model_a),
        ("msa", args.model_b),
        ("direct", args.model_b),
    )
    tables = {}
    headlines = {}
    for architecture, model in keys:
        directory = results_dir(model, direct=architecture == "direct")
        if not directory.is_dir():
            raise SystemExit(f"missing results directory: {directory}")
        run_items = load_run_items(directory)
        found = {row["item_id"] for row in run_items}
        missing = catalog_ids - found
        if missing:
            raise SystemExit(f"{directory} is missing {', '.join(sorted(missing))}")
        scored = human_agreement(responses, run_items)
        if scored.get("error"):
            raise SystemExit(f"{directory}: {scored['error']}")
        tables[(architecture, model)] = scored["per_item"]
        headlines[(architecture, model)] = scored
    report = compare_scores(
        tables,
        model_a=args.model_a,
        model_b=args.model_b,
        n_bootstrap=args.bootstrap,
        n_permutations=args.permutations,
        seed=args.seed,
    )
    for (architecture, model), scored in headlines.items():
        for metric in (
            "majority_agreement",
            "response_agreement",
            "pearson_r",
            "mean_wasserstein",
        ):
            got = report["metrics"][metric]["cells"][architecture][model]
            expected = scored[metric]
            if abs(got - expected) > 1e-8:
                raise SystemExit(
                    f"{metric} for {architecture} {model} is {got}, expected {expected}"
                )
    report["directories"] = {
        f"{architecture}/{model}": str(results_dir(model, direct=architecture == "direct"))
        for architecture, model in keys
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    model_a = args.model_a.split("/")[-1]
    model_b = args.model_b.split("/")[-1]
    print(f"{report['n_items']} items.")
    titles = {
        "majority_agreement": "Majority-vote agreement",
        "response_agreement": "Answer-level agreement",
        "pearson_r": "Pearson r",
        "mean_wasserstein": "Mean |human yes-rate - model rate|",
    }
    effects = (
        ("architecture", "MSA - direct"),
        ("model", f"{model_a} - {model_b}"),
        ("interaction", "interaction"),
    )
    for key, title in titles.items():
        print(f"{title}:")
        for effect, label in effects:
            row = report["metrics"][key][effect]
            p_value = row["p"]
            if p_value is None:
                p_text = "n/a"
            elif p_value < 1e-4:
                p_text = f"{p_value:.2e}"
            else:
                p_text = f"{p_value:.4f}"
            print(f"  {label}: {row['estimate']:+.3f} (p={p_text})")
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

    compare = sub.add_parser(
        "compare",
        help="test MSA against direct, and one model against the other",
    )
    compare.add_argument("--responses", type=Path, required=True)
    compare.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    compare.add_argument("--model-a", required=True, help="contrasts are this model minus --model-b")
    compare.add_argument("--model-b", required=True)
    compare.add_argument("--bootstrap", type=int, default=10000)
    compare.add_argument("--permutations", type=int, default=10000)
    compare.add_argument("--seed", type=int, default=0)
    compare.add_argument("--out", type=Path, default=Path("results/comparison.json"))
    compare.set_defaults(func=_cmd_compare)

    test = sub.add_parser("selftest", help="check items, prompts, and WebPPL")
    test.set_defaults(func=_cmd_selftest)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
