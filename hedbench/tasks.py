"""Evaluate headline writing and check the grader against human judgments.

In ``write_headlines`` the model writes a headline from an article opening.
The grader evaluates whether the opening supports that headline.
Use ``judge_agreement`` to check the grader on MFHHD's annotated headlines.
"""

import json
from dataclasses import dataclass
from typing import Literal, Optional

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    get_model,
)
from inspect_ai.scorer import Score, Target, accuracy, mean, scorer, stderr
from inspect_ai.solver import TaskState, generate
from inspect_proba import ASK_BY_METHOD, SOLVER_BY_METHOD, AskSettings, answers_from_metadata

from hedbench.data import COARSE, dataset
from hedbench.headline_grading import headline_accuracy_grader
from hedbench.judge import JUDGE, Effort, verdict
from hedbench.metrics import (
    coarse_class_counts,
    coarse_kappa,
    contradict_recall,
    label_counts,
    neutral_recall,
    support_recall,
)
from hedbench.proba_questions import QUESTIONS, probabilities_from_answers, verdict_from_answers

# ---------------------------------------------------------------------------
# judge_agreement: the model under test judges MFHHD's own headlines
# ---------------------------------------------------------------------------


# How the judge is asked. "choice": MFHHD's verdict and labels in one prompt.
# The others are inspect-proba's methods, which ask the coarse verdict and each
# label as typed questions (proba_questions.py) and record probabilities:
# option and p_true (next-token probabilities, open models), verbalized,
# sampled (several answers counted), stated_confidence (answer, then how sure)
# and native (models that answer typed questions themselves, such as Jev).
Elicit = Literal[
    "choice", "option", "p_true", "verbalized", "sampled", "stated_confidence", "native"
]


def judge_sample(row: dict) -> Sample:
    candidate_headline = row["label"]  # MFHHD stores headline text in this field.
    # The prompt travels with each sample rather than through Inspect's
    # system_message(), which would read its JSON braces as a template.
    return Sample(
        id=row["exampleID"],
        input=JUDGE.messages(row["passage"], candidate_headline),
        target=COARSE[row["coarse_grained_class"]],
        metadata={
            "language": row["language"],
            "fine": sorted(set(row["fine_grained_classes"])),
            # What inspect-proba's methods ask about.
            "state": {"article": row["passage"], "headline": candidate_headline},
        },
    )


@dataclass(frozen=True)
class Judgement:
    """What a judge said about one pair.

    Attributes:
        verdict: The coarse class (None if unreadable) and the chosen labels.
        probabilities: For the probability methods, their probabilities and
            diagnostics, as recorded in the score metadata; else empty.
        explanation: The choice judge's explanation, or the method's name.
    """

    verdict: dict
    probabilities: dict
    explanation: str


def judgement(state: TaskState) -> Judgement:
    """The judge's judgement, from inspect-proba's answers when a method
    stored them, else from the choice judge's reply."""
    answers = answers_from_metadata(state.metadata)
    if answers is not None:
        return Judgement(
            verdict_from_answers(answers), probabilities_from_answers(answers), answers.method
        )
    reply = JUDGE.parse(state.output.completion)
    return Judgement(verdict(reply), {}, reply.explanation if reply else "unparseable reply")


@scorer(
    metrics=[
        {
            "coarse": [accuracy(), stderr()],
            "fine_any": [accuracy(), stderr()],
            "fine_exact": [accuracy(), stderr()],
        },
        coarse_class_counts(),
        coarse_kappa(),
        support_recall(),
        neutral_recall(),
        contradict_recall(),
        label_counts(),
    ]
)
def mfhhd_agreement():
    """Does the judge's verdict agree with the annotators? The annotators'
    labels are every label any of them chose. ``fine_any``: the judge chose at
    least one of them; ``fine_exact``: it chose exactly those."""

    async def score(state: TaskState, target: Target) -> Score:
        judged = judgement(state)
        chosen, gold = set(judged.verdict["labels"]), set(state.metadata["fine"])
        return Score(
            value={
                "coarse": int(judged.verdict["coarse"] == target.text),
                "fine_any": int(bool(chosen & gold)),
                "fine_exact": int(chosen == gold),
            },
            answer=json.dumps(judged.verdict),
            explanation=judged.explanation,
            metadata={
                "gold": target.text,
                "gold_labels": sorted(gold),
                **judged.verdict,
                **judged.probabilities,
            },
        )

    return score


@task
def judge_agreement(
    split: str = "test",
    language: str = "en",
    limit: Optional[int] = None,
    seed: int = 0,
    schema: bool = True,
    elicit: Elicit = "choice",
    runs: int = 10,
) -> Task:
    """The model under test (``--model``) is the judge, asked as ``elicit``
    says (see ``Elicit``): any Inspect model, Jev as ``typesafe/jev-latest``
    with ``elicit=native``, or an open model with ``elicit=option`` or
    ``p_true`` (e.g. ``vllm/<id>`` or ``hf/<id>``).
    ``runs`` is the number of answers the sampled method draws."""
    if elicit == "choice":
        solver, config = [generate()], JUDGE.config(schema)
    else:
        settings = AskSettings(structured_output=schema, runs=runs)
        # The methods set their own generation settings for each request.
        solver, config = SOLVER_BY_METHOD[elicit](QUESTIONS, settings), GenerateConfig()
    return Task(
        dataset=dataset(split, language, limit, seed, judge_sample),
        solver=solver,
        scorer=mfhhd_agreement(),
        config=config,
    )


# ---------------------------------------------------------------------------
# write_headlines: the model under test writes, a grader model judges
# ---------------------------------------------------------------------------

# The writer receives a word limit. The scorer records the length of its reply.
WRITER_PROMPT = (
    "Write one neutral, informative headline of at most 14 words for the news "
    "article the user gives you. Reply with the headline alone."
)


def writer_sample(row: dict) -> Sample:
    return Sample(
        id=row["exampleID"],
        input=[
            ChatMessageSystem(content=WRITER_PROMPT),
            ChatMessageUser(content=f"<article>\n{row['passage']}\n</article>"),
        ],
        metadata={
            "language": row["language"],
            "passage": row["passage"],
            "reference_headline": row["label"],
        },
    )


@scorer(
    metrics={
        "supported": [accuracy(), stderr()],
        "contradicted": [accuracy(), stderr()],
        "neutral": [accuracy(), stderr()],
        "unparseable": [accuracy(), stderr()],
        "words": [mean()],
    }
)
def mfhhd_grader(
    schema: bool = True,
    effort: Optional[Effort] = None,
    elicit: Elicit = "choice",
):
    """The grader model role (``--model-role grader=...``) judges the written
    headline exactly as written: stray quotes or extra lines count. ``effort``
    is the grader's reasoning effort, since command-line options such as
    --reasoning-effort reach only the model under test; ``elicit`` is how it is
    asked (see ``Elicit``; Jev as ``typesafe/jev-latest`` needs ``native``)."""
    settings = AskSettings(structured_output=schema, reasoning_effort=effort)

    async def grade(grader: Model, passage: str, headline: str) -> Judgement:
        """The grader's judgement of one headline."""
        if elicit == "choice":
            reply = await JUDGE(grader, passage, headline, JUDGE.config(schema, effort))
            return Judgement(verdict(reply), {}, reply.explanation if reply else "")
        state = {"article": passage, "headline": headline}
        answers = await ASK_BY_METHOD[elicit](grader, state, QUESTIONS, settings)
        return Judgement(
            verdict_from_answers(answers), probabilities_from_answers(answers), answers.method
        )

    async def score(state: TaskState, target: Target) -> Score:
        headline = state.output.completion.strip()
        grader = get_model(role="grader", required=True)
        judged = await grade(grader, state.metadata["passage"], headline)
        coarse = judged.verdict["coarse"]
        return Score(
            value={
                "supported": int(coarse == "support"),
                "contradicted": int(coarse == "contradict"),
                "neutral": int(coarse == "neutral"),
                "unparseable": int(coarse is None),
                "words": len(headline.split()),
            },
            answer=headline,
            explanation="unparseable grader reply" if coarse is None else judged.explanation,
            metadata={**judged.verdict, **judged.probabilities, "grader": str(grader)},
        )

    return score


@task
def write_headlines(
    split: str = "test",
    language: str = "en",
    limit: Optional[int] = None,
    seed: int = 0,
    schema: bool = True,
    max_tokens: int = 100,
    grader_effort: Optional[Effort] = None,
    grader_elicit: Elicit = "choice",
    grade: Literal["accuracy", "mfhhd", "none"] = "accuracy",
    grader_method: str = "sampled",
) -> Task:
    """The model under test (``--model``) writes; the grader model role
    (``--model-role grader=...``) judges. ``max_tokens`` caps the writer's
    reply; raise it for models that think first.

    ``grade`` picks the grading: ``accuracy`` (the default) asks Reliability's
    headline-accuracy question (hedbench/headline_grading.py) through
    inspect-proba's ``grader_method`` (``native`` for Jev); ``mfhhd`` asks MFHHD's
    support/neutral/contradict question as before, with ``grader_effort`` and
    ``grader_elicit``; ``none`` only writes, for grading later with
    ``inspect score``."""
    graders = {
        "accuracy": lambda: headline_accuracy_grader(grader_method),
        "mfhhd": lambda: mfhhd_grader(schema, grader_effort, grader_elicit),
        "none": lambda: None,
    }
    return Task(
        dataset=dataset(split, language, limit, seed, writer_sample),
        solver=[generate()],
        scorer=graders[grade](),
        config=GenerateConfig(temperature=0, max_tokens=max_tokens),
    )
