"""Run the model directly on the items."""

from __future__ import annotations

import json
import re
from pathlib import Path

from msa.evaluate import correct, item_path
from msa.llm import LLM
from msa.pipeline import _write


_YES_NO = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def question_prompt(item: dict) -> str:
    said = "\n".join(sentence.strip() for sentence in item["observations"])
    return (
        "Read the background and what was said, then answer the question.\n"
        "Answer from the perspective of someone who heard the remark, not as a linguist.\n"
        "Reply with one word: yes or no.\n"
        "\n"
        f"Background: {item['background'].strip()}\n"
        "\n"
        "What was said:\n"
        f"{said}\n"
        "\n"
        f"Question: {item['question'].strip()}\n"
    )


def parse_answer(text: str) -> str | None:
    match = _YES_NO.search(text or "")
    if match is None:
        return None
    return match.group(1).lower()


def run_direct(llm: LLM, items: list[dict], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        path = item_path(results_dir, item["id"])
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get("prediction") in ("yes", "no"):
                print(f"skip {item['id']} prediction={saved['prediction']}", flush=True)
                continue
        prompt = question_prompt(item)
        raw = llm.complete(None, prompt, temperature=0, max_tokens=256).text
        prediction = parse_answer(raw)
        record = {
            "item_id": item["id"],
            "maxim": item["maxim"],
            "question": item["question"],
            "gold": item["gold"],
            "prompt": prompt,
            "raw": raw,
            "prediction": prediction,
            "correct": correct(prediction, item["gold"]) if prediction in ("yes", "no") else False,
        }
        _write(path, record)
        print(f"{item['id']} prediction={prediction} gold={item['gold']}", flush=True)
