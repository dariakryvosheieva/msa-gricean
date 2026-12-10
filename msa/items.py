"""Gricean background-observation-question items."""

from __future__ import annotations

import json
from pathlib import Path

MAXIMS = ("quantity", "quality", "relevance", "clarity")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ITEMS = ROOT / "inputs" / "items" / "gricean_items.json"


def load_items(path: Path | None = None) -> list[dict]:
    path = Path(path) if path else DEFAULT_ITEMS
    items = json.loads(path.read_text())
    if not isinstance(items, list) or len(items) != 16:
        raise ValueError(f"{path} should contain 16 items, found {len(items) if isinstance(items, list) else type(items)}")
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("item ids must be unique")
    for item in items:
        if item.get("maxim") not in MAXIMS:
            raise ValueError(f"{item.get('id')} has maxim {item.get('maxim')!r}")
    for item in items:
        if item["gold"] not in ("yes", "no"):
            raise ValueError(f"{item['id']} has gold {item['gold']!r}")
        for key in ("background", "observations", "question", "rationale"):
            if not item.get(key):
                raise ValueError(f"{item['id']} is missing {key}")
        if not isinstance(item["observations"], list):
            raise ValueError(f"{item['id']} observations must be a list")
    return items


def render_scenario(item: dict) -> str:
    """Format one item the way MSA vignettes are formatted in the paper."""
    observations = "\n".join(sentence.strip() for sentence in item["observations"])
    return (
        "<START_SCENARIO>\n"
        "BACKGROUND\n"
        f"{item['background'].strip()}\n"
        "\n"
        "CONDITIONS\n"
        f"{observations}\n"
        "\n"
        "QUERIES\n"
        f"Query 1: {item['question'].strip()}\n"
        "<END_SCENARIO>\n"
    )
