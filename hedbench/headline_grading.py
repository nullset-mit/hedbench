"""Grading written headlines with Reliability's headline-accuracy question: how
accurately does the headline describe the article? (inaccurate, fairly
inaccurate, fairly accurate, accurate: levels 0-3).

The grader is the ``grader`` model role. A grader that gives probabilities
(Jev through ``method=native``, or ``verbalized``) is scored by its
probability-weighted average level, rounded, which agreed best with HedBench's
gold labels; a grader giving one answer is scored by that answer.

Writing and grading are separate, so a writer's log can be graded, or graded
again by another judge, without writing anything anew::

    inspect score <writer log> --scorer hedbench/headline_accuracy_grader \\
        -S method=native --model-role grader=typesafe/jev-latest

TODO: grade with a stronger judge too (for example Claude Sonnet 5.5, about $3
for 13,000 headlines); Jev is used for now because it is cheap and agrees with
the gold labels at ordinal alpha 0.83.
"""

from inspect_ai.model import get_model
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
from inspect_proba import ASK_BY_METHOD, AskSettings

from hedbench.rubric_questions import chosen_groups

GROUP, QUESTION = "reliability", "headline_accuracy"
TOP_LEVEL = 3


def graded_level(answer: dict | None) -> int | None:
    """The level a grader's answer stands for: its rounded average level when it
    gave probabilities, else its one level; None if it gave no answer."""
    if answer is None:
        return None
    if answer.get("probabilities"):
        return int(answer["score"] + 0.5)
    return int(answer["level"])


@metric
def mean_level() -> Metric:
    """The mean graded level over the headlines the grader answered for."""

    def compute(scores: list[SampleScore]) -> float:
        levels = [
            s.score.metadata["level"]
            for s in scores
            if (s.score.metadata or {}).get("level") is not None
        ]
        return sum(levels) / len(levels) if levels else float("nan")

    return compute


@scorer(
    metrics=[
        {"accurate": [accuracy(), stderr()], "unparseable": [accuracy()], "words": [mean()]},
        mean_level(),
    ]
)
def headline_accuracy_grader(method: str = "sampled", max_tokens: int = 1500):
    """The ``grader`` model role rates the written headline, exactly as written
    (stray quotes or extra lines count), against the article the writer saw.
    ``method`` is how it is asked (``native`` for Jev); the default is one plain
    answer at temperature 0."""
    questions = chosen_groups(GROUP)[GROUP]["questions"]
    settings = AskSettings(runs=1, sampling_temperature=0.0, smoothing=0.0, max_tokens=max_tokens)

    async def score(state: TaskState, target: Target) -> Score:
        headline = state.output.completion.strip()
        grader = get_model(role="grader", required=True)
        shown = {"article": state.metadata["passage"], "headline": headline}
        answers = await ASK_BY_METHOD[method](grader, shown, questions, settings)
        answer = answers.model_dump(mode="json")["answers"].get(QUESTION)
        level = graded_level(answer)
        return Score(
            value={
                "accurate": int(level == TOP_LEVEL),
                "unparseable": int(level is None),
                "words": len(headline.split()),
            },
            answer=headline,
            metadata={
                "level": level,
                "answer": answer,
                "grader": str(grader),
                "method": method,
                "unanswered": answers.unanswered,
            },
        )

    return score
