"""MFHHD's article–headline pairs as Inspect datasets (run data/download.py first)."""

import json
import random
from pathlib import Path
from typing import Callable, Optional

from inspect_ai.dataset import MemoryDataset, Sample

DATA = Path(__file__).with_name("data") / "mfhhd"
COARSE = {"Yes": "support", "Maybe": "neutral", "No": "contradict"}


def dataset(
    split: str,
    language: str,
    limit: Optional[int],
    seed: int,
    make_sample: Callable[[dict], Sample],
) -> MemoryDataset:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive number of examples")
    path = DATA / f"all_{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run python data/download.py first")
    rows = json.loads(path.read_text())
    if language != "all":
        rows = [r for r in rows if r["language"] == language]
    if limit is not None:
        rows = random.Random(seed).sample(rows, min(limit, len(rows)))
    return MemoryDataset([make_sample(r) for r in rows], name=f"mfhhd-{split}-{language}")
