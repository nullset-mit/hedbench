"""Per-class metrics for judge_agreement.

Each metric reads the score metadata the judge_agreement scorer writes:
``gold`` and ``coarse`` (the annotators' and the judge's coarse class),
``gold_labels`` and ``labels`` (their fine-grained labels).
"""

from typing import List, Mapping, Set, Tuple

from inspect_ai.scorer import Metric, SampleScore, metric

from hedbench.judge import Label

Pairs = List[Tuple[Set[str], Set[str]]]


def recall(pairs: Pairs, cls: str) -> float:
    """Of the pairs whose gold set holds ``cls``, the share whose predicted set does too."""
    hits = [cls in predicted for gold, predicted in pairs if cls in gold]
    return sum(hits) / len(hits) if hits else float("nan")


def coarse_pairs(scores: List[SampleScore]) -> Pairs:
    # An unparseable reply has no coarse class, so it matches none.
    meta = [s.score.metadata or {} for s in scores]
    return [({m["gold"]}, {m["coarse"] or ""}) for m in meta]


def coarse_recall(cls: str) -> Metric:
    def compute(scores: List[SampleScore]) -> float:
        return recall(coarse_pairs(scores), cls)

    return compute


@metric
def support_recall() -> Metric:
    return coarse_recall("support")


@metric
def neutral_recall() -> Metric:
    return coarse_recall("neutral")


@metric
def contradict_recall() -> Metric:
    return coarse_recall("contradict")


@metric
def coarse_class_counts() -> Metric:
    """Number of reference examples in the denominator of each class recall."""

    def compute(scores: List[SampleScore]) -> Mapping[str, int]:
        counts = {"support_pairs": 0, "neutral_pairs": 0, "contradict_pairs": 0}
        for sample in scores:
            gold = (sample.score.metadata or {})["gold"]
            counts[f"{gold}_pairs"] += 1
        return counts

    return compute


@metric
def coarse_kappa() -> Metric:
    """Cohen's kappa between the annotators' coarse class and the judge's:
    agreement corrected for what the two would reach by chance given how often
    each uses each class. 0 is chance, 1 is perfect. An unparseable reply
    counts as a class of its own, so it is always a disagreement."""

    def compute(scores: List[SampleScore]) -> float:
        meta = [s.score.metadata or {} for s in scores]
        pairs = [(m["gold"], m["coarse"] or "unparseable") for m in meta]
        n = len(pairs)
        if not n:
            return float("nan")
        observed = sum(g == p for g, p in pairs) / n
        classes = {c for pair in pairs for c in pair}
        chance = sum(
            (sum(g == c for g, _ in pairs) / n) * (sum(p == c for _, p in pairs) / n)
            for c in classes
        )
        return (observed - chance) / (1 - chance) if chance < 1 else float("nan")

    return compute


# Group labels by coarse verdict for display.
LABEL_REPORT_ORDER: List[Label] = [
    "direct_contradiction",
    "incorrect_number",
    "opinion_as_fact",
    "unsupported_additional_info",
    "miss_important_info",
    "off_topic",
    "neither_support_nor_contradiction",
    "match",
]


@metric
def label_counts() -> Metric:
    """For each fine-grained label in report order: ``<label>_tp``, pairs
    the annotators and the judge both gave it; ``<label>_fp``, pairs only the
    judge gave it; ``<label>_fn``, pairs only the annotators gave it."""

    def compute(scores: List[SampleScore]) -> Mapping[str, int]:
        meta = [s.score.metadata or {} for s in scores]
        pairs = [(set(m.get("gold_labels", [])), set(m.get("labels", []))) for m in meta]
        out: dict = {}
        for label in LABEL_REPORT_ORDER:
            out[f"{label}_tp"] = sum(label in gold and label in chosen for gold, chosen in pairs)
            out[f"{label}_fp"] = sum(
                label not in gold and label in chosen for gold, chosen in pairs
            )
            out[f"{label}_fn"] = sum(
                label in gold and label not in chosen for gold, chosen in pairs
            )
        return out

    return compute
