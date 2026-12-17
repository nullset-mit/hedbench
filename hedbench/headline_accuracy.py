"""Evaluate a judge on headline accuracy: the model under test rates how
accurately each MFHHD headline describes its article (Reliability's question:
inaccurate, fairly inaccurate, fairly accurate, accurate), and its levels are
scored against HedBench's gold levels (rubric/headline_accuracy_gold.json).

The gold levels come from three judges (Opus 5.5, Gemini 4 Carbon and
gpt-6.2-sol) where they agree within one level, and a human vote otherwise, on
the 1,000 English test pairs; scoring those three judges against them is
circular.

    inspect eval hedbench/headline_accuracy --model <model>
"""

import json
import random
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import (
    Metric,
    SampleScore,
    Score,
    Target,
    accuracy,
    mean,
    metric,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState
from inspect_proba import AskSettings

from hedbench.data import DATA
from hedbench.rubric_questions import METADATA_KEY, ask_rubric, chosen_groups

GOLD_PATH = Path(__file__).with_name("rubric") / "headline_accuracy_gold.json"
GROUP, QUESTION = "reliability", "headline_accuracy"


def gold_dataset(
    limit: int | None,
    per_level: int | None = None,
    seed: int = 0,
    exclude_per_level: int | None = None,
) -> MemoryDataset:
    """The pairs with a gold level, in id order: all of them, the first ``limit``,
    or ``per_level`` pairs drawn (seeded) from each gold level. ``exclude_per_level``
    leaves out the pairs that ``per_level`` with that number (and seed) would draw."""
    gold = json.loads(GOLD_PATH.read_text())
    rows = {
        str(r["exampleID"]): r for r in json.loads((DATA / f"all_{gold['split']}.json").read_text())
    }
    levels = gold["levels_by_pair"]
    pairs = sorted(levels, key=int)
    if exclude_per_level is not None:
        drawn = {s.id for s in gold_dataset(None, exclude_per_level, seed)}
        pairs = [p for p in pairs if p not in drawn]
    if per_level is not None:
        rng = random.Random(seed)
        pairs = sorted(
            (
                p
                for level in sorted(set(levels.values()))
                for p in rng.sample([q for q in pairs if levels[q] == level], per_level)
            ),
            key=int,
        )
    pairs = pairs[:limit]
    return MemoryDataset(
        [
            Sample(
                id=p,
                input=rows[p]["label"],
                target=str(gold["levels_by_pair"][p]),
                metadata={"article": rows[p]["passage"], "headline": rows[p]["label"]},
            )
            for p in pairs
        ],
        name="mfhhd-test-en-headline-accuracy",
    )


@metric
def ordinal_alpha() -> Metric:
    """Krippendorff's ordinal alpha between the judge's and the gold levels,
    the measure HedBench's report uses for agreement among judges. Unanswered
    pairs are left out of it (the ``unanswered`` metric counts them)."""

    def compute(scores: list[SampleScore]) -> float:
        import krippendorff
        import numpy as np

        meta = [s.score.metadata or {} for s in scores]
        data = np.array(
            [
                [m["gold"] for m in meta],
                [np.nan if m["level"] is None else m["level"] for m in meta],
            ],
            dtype=float,
        )
        if len(np.unique(data[~np.isnan(data)])) < 2:
            return float("nan")
        return float(krippendorff.alpha(reliability_data=data, level_of_measurement="ordinal"))

    return compute


@metric
def unanswered() -> Metric:
    """The share of pairs the judge gave no readable level for."""

    def compute(scores: list[SampleScore]) -> float:
        return sum((s.score.metadata or {})["level"] is None for s in scores) / len(scores)

    return compute


@scorer(
    metrics=[
        {
            "exact": [accuracy(), stderr()],
            "within_one": [accuracy(), stderr()],
            "abs_error": [mean()],
        },
        ordinal_alpha(),
        unanswered(),
    ]
)
def headline_accuracy_agreement():
    """Does the judge's level match the gold level, or come within one? An
    unanswered pair is wrong on both, counts as an error of 3 levels, and is
    left out of the alpha."""

    async def score(state: TaskState, target: Target) -> Score:
        gold = int(target.text)
        answer = state.metadata[METADATA_KEY][GROUP]["answers"].get(QUESTION)
        level = answer["level"] if answer else None
        error = 3 if level is None else abs(level - gold)
        return Score(
            value={"exact": int(error == 0), "within_one": int(error <= 1), "abs_error": error},
            answer="unanswered" if level is None else str(level),
            metadata={"gold": gold, "level": level},
        )

    return score


@task
def headline_accuracy(
    limit: int | None = None,
    per_level: int | None = None,
    seed: int = 0,
    exclude_per_level: int | None = None,
    method: str = "sampled",
    runs: int = 1,
    temperature: float = 0.0,
    smoothing: float = 0.0,
    max_tokens: int = 1500,
    confidence_bins: int | None = None,
) -> Task:
    """The model under test rates each headline's accuracy against its article,
    scored against the gold levels. By default one plain answer at temperature 0;
    any inspect-proba method can be named instead. ``per_level`` draws that many
    pairs from each gold level (seeded by ``seed``), for a balanced subset;
    ``exclude_per_level`` runs the rest instead. ``smoothing`` is added to each
    level's vote count when ``method=sampled`` draws several ``runs``. With
    ``method=stated_confidence``, ``confidence_bins=10`` asks for one of the ten bin
    midpoints (0.05, ..., 0.95) as the confidence."""
    settings = AskSettings(
        runs=runs, sampling_temperature=temperature, smoothing=smoothing, max_tokens=max_tokens,
        confidence_bins=confidence_bins,
    )
    return Task(
        dataset=gold_dataset(limit, per_level, seed, exclude_per_level),
        solver=ask_rubric(chosen_groups(GROUP), method, settings),
        scorer=headline_accuracy_agreement(),
    )
