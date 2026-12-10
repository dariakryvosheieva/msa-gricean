"""Assemble prompts in the MSA's vignette format, for each stage (parse/informal/WebPPL model)."""

from __future__ import annotations

import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "inputs" / "prompts"
EXAMPLE_DIR = ROOT / "inputs" / "examples"


PROGRAM_SYNTAX_REMINDER = """\
WebPPL is a restricted subset of JavaScript. Follow these rules in the program:
- Bind each name once with `var name = ...`. Later assignment (`name = ...`), `+=`, and loops (`for`, `while`) are illegal.
- Define every function used in a condition() or a query above that call, under that exact name. A parameter must not reuse a function's name.
- `any` and `all` take a predicate and a list: `any(function(x) { return x; }, xs)`. Do not pass them a list of booleans.
- Negation is `!`. There is no `not` operator.
"""

PARSE_EXAMPLE_MARK = "<SHUFFLED EXAMPLES OF SCENARIOS AND START_LANGUAGE_TO_WEBPPL_CODE DELIMITED BLOCK INJECTED HERE>"
INFORMAL_EXAMPLE_MARK = "<SHUFFLED EXAMPLES UP TO DEPENDENCY GRAPH INJECTED HERE>"
MODEL_EXAMPLE_MARK = "<SHUFFLED EXAMPLES INCLUDING ALL SCENARIOS, PARSES, INFORMAL KNOWLEDGE, AND DEPENDENCY GRAPH, AND PROBABILISTIC PROGRAMS INJECTED HERE>"


def _read(path: Path) -> str:
    return path.read_text()


def load_system_prompt() -> str:
    return _read(PROMPT_DIR / "generate-system-prompt.txt").strip() + "\n"


def _slice(text: str, end_tag: str | None) -> str:
    if end_tag is None:
        return text.strip()
    end = text.find(end_tag)
    if end < 0:
        raise ValueError(f"example is missing {end_tag}")
    return text[: end + len(end_tag)].strip()


def load_examples() -> dict[str, list[str]]:
    files = sorted(EXAMPLE_DIR.glob("*.txt"))
    if len(files) < 1:
        raise FileNotFoundError(f"no few-shot examples in {EXAMPLE_DIR}")
    raw = [_read(path) for path in files]
    return {
        "parse": [_slice(text, "<END_LANGUAGE_TO_WEBPPL_CODE>") for text in raw],
        "informal": [_slice(text, "<END_SCRATCHPAD>") for text in raw],
        "model": [_slice(text, "<END_WEBPPL_MODEL>") for text in raw],
    }


def _join(chunks: list[str], rng: random.Random) -> str:
    order = chunks[:]
    rng.shuffle(order)
    return "\n\n".join(order)


def parsing_prompt(scenario: str, examples: dict[str, list[str]], rng: random.Random) -> str:
    frame = _read(PROMPT_DIR / "generate-parsing.txt")
    frame = frame.replace(PARSE_EXAMPLE_MARK, _join(examples["parse"], rng))
    return frame.replace("<SCENARIO_INJECTED_HERE>", scenario.strip())


def informal_prompt(scenario: str, parse: str, examples: dict[str, list[str]], rng: random.Random) -> str:
    frame = _read(PROMPT_DIR / "generate-informal-background-knowledge-and-dependency-graph.txt")
    frame = frame.replace(INFORMAL_EXAMPLE_MARK, _join(examples["informal"], rng))
    bundle = scenario.strip() + "\n\n" + parse.strip() + "\n"
    return frame.replace("<SCENARIO_AND_PARSE_INJECTED_HERE>", bundle)


def model_prompt(
    scenario: str,
    parse: str,
    informal: str,
    examples: dict[str, list[str]],
    rng: random.Random,
    repair: tuple[str, str] | None = None,
) -> str:
    frame = _read(PROMPT_DIR / "generate-model.txt")
    frame = frame.replace(MODEL_EXAMPLE_MARK, _join(examples["model"], rng))
    bundle = "\n\n".join([scenario.strip(), parse.strip(), informal.strip()]) + "\n"
    prompt = frame.replace(
        "<SCENARIO, PARSE, INFORMAL KNOWLEDGE, AND DEPENDENCY GRAPH INJECTED HERE>",
        bundle,
    )
    if repair is None:
        return prompt
    program, error = repair
    return (
        prompt
        + "\nThe program below failed to run in WebPPL. Write the model again so that it runs.\n"
        + "Define every function a condition() call uses, under that exact name.\n"
        + "WebPPL has no assignment. Bind a name with `var name = ...` and do not later write `name = ...`.\n\n"
        + f"WebPPL error:\n{error.strip()}\n\n"
        + f"Previous program:\n{program.strip()}\n"
    )


def score_parse_prompt(parse: str) -> str:
    frame = _read(PROMPT_DIR / "score-parsing.txt")
    return frame.replace("<PARSE_INJECTED_HERE>", parse.strip())


def score_informal_prompt(informal: str) -> str:
    frame = _read(PROMPT_DIR / "score-informal-background-and-dependency-graph.txt")
    return frame.replace("<INJECTED_INFORMAL_BACKGROUND_AND_DEPENDENCY_GRAPH_HERE>", informal.strip())


_SCORE_PATTERNS = (
    re.compile(r"(\d+(?:\.\d+)?)\s*/\s*10"),
    re.compile(r"(?:rating|score)\s*(?:of|is|:)?\s*(\d+(?:\.\d+)?)", re.I),
)


def parse_score(text: str) -> float:
    """Pull a 0-10 rating out of a grader response. Unparseable scores are 0."""
    for pattern in _SCORE_PATTERNS:
        found = pattern.search(text)
        if found:
            return max(0.0, min(10.0, float(found.group(1))))
    numbers = re.findall(r"\b(10|[0-9])(?:\.\d+)?\b", text)
    if not numbers:
        return 0.0
    return max(0.0, min(10.0, float(numbers[-1])))


def between(text: str, start: str, end: str) -> str | None:
    i = text.find(start)
    if i < 0:
        return None
    j = text.find(end, i + len(start))
    if j < 0:
        return text[i + len(start):].strip()
    return text[i + len(start): j].strip()


def extract_parse(text: str) -> str:
    body = between(text, "<START_LANGUAGE_TO_WEBPPL_CODE>", "<END_LANGUAGE_TO_WEBPPL_CODE>")
    if body:
        return "<START_LANGUAGE_TO_WEBPPL_CODE>\n" + body + "\n<END_LANGUAGE_TO_WEBPPL_CODE>"
    return text.strip()


def extract_informal(text: str) -> str:
    body = between(text, "<START_SCRATCHPAD>", "<END_SCRATCHPAD>")
    if body:
        return "<START_SCRATCHPAD>\n" + body + "\n<END_SCRATCHPAD>"
    return text.strip()


def extract_model_code(text: str) -> str:
    body = between(text, "<START_WEBPPL_MODEL>", "<END_WEBPPL_MODEL>")
    code = body if body is not None else text
    code = re.sub(r"```(?:webppl|javascript|js)?", "", code)
    code = code.replace("```", "")
    code = re.sub(r"var\s+posterior\s*=\s*Infer\([\s\S]*?\)\s*;", "", code)
    code = re.sub(r"viz(?:\.table)?\s*\([\s\S]*?\)\s*;", "", code)
    return code.strip()
