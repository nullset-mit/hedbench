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


def gold_dataset(limit: int | None) -> MemoryDataset:
    """The pairs with a gold level, in id order, optionally the first ``limit``."""
    gold = json.loads(GOLD_PATH.read_text())
    rows = {
        str(r["exampleID"]): r for r in json.loads((DATA / f"all_{gold['split']}.json").read_text())
    }
    pairs = sorted(gold["levels_by_pair"], key=int)[:limit]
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
def quadratic_kappa() -> Metric:
    """Cohen's kappa with quadratic weights between the judge's and gold levels;
    an unanswered pair counts as the level farthest from gold."""

    def compute(scores: list[SampleScore]) -> float:
        levels = 4
        pairs = []
        for s in scores:
            meta = s.score.metadata or {}
            gold, judged = meta["gold"], meta["level"]
            pairs.append((gold, judged if judged is not None else (0 if gold >= 2 else 3)))
        n = len(pairs)
        observed = [[0.0] * levels for _ in range(levels)]
        for g, j in pairs:
            observed[g][j] += 1 / n
        gold_share = [sum(row) for row in observed]
        judged_share = [sum(observed[g][j] for g in range(levels)) for j in range(levels)]
        weight = lambda g, j: (g - j) ** 2 / (levels - 1) ** 2  # noqa: E731
        disagreement = sum(
            weight(g, j) * observed[g][j] for g in range(levels) for j in range(levels)
        )
        expected = sum(
            weight(g, j) * gold_share[g] * judged_share[j]
            for g in range(levels)
            for j in range(levels)
        )
        return 1 - disagreement / expected if expected else float("nan")

    return compute


@scorer(
    metrics=[
        {
            "exact": [accuracy(), stderr()],
            "within_one": [accuracy(), stderr()],
            "abs_error": [mean()],
        },
        quadratic_kappa(),
    ]
)
def headline_accuracy_agreement():
    """Does the judge's level match the gold level, or come within one? An
    unanswered pair is wrong on both and counts as an error of 3 levels."""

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
    method: str = "sampled",
    runs: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 1500,
) -> Task:
    """The model under test rates each headline's accuracy against its article,
    scored against the gold levels. By default one plain answer at temperature 0;
    any inspect-proba method can be named instead."""
    settings = AskSettings(
        runs=runs, sampling_temperature=temperature, smoothing=0.0, max_tokens=max_tokens
    )
    return Task(
        dataset=gold_dataset(limit),
        solver=ask_rubric(chosen_groups(GROUP), method, settings),
        scorer=headline_accuracy_agreement(),
    )
