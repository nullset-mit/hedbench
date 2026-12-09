"""Evaluate headline writing and check the grader against human judgments.

In ``write_headlines`` the model writes a headline from an article opening.
The grader evaluates whether the opening supports that headline.
Use ``judge_agreement`` to check the grader on MFHHD's annotated headlines.
"""

import json
from typing import Optional

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    get_model,
)
from inspect_ai.scorer import Score, Target, accuracy, mean, scorer, stderr
from inspect_ai.solver import TaskState, generate

from hedbench.data import COARSE, dataset
from hedbench.judge import JUDGE, Effort, verdict
from hedbench.metrics import (
    coarse_class_counts,
    coarse_kappa,
    contradict_recall,
    label_counts,
    neutral_recall,
    support_recall,
)


# ---------------------------------------------------------------------------
# judge_agreement: the model under test judges MFHHD's own headlines
# ---------------------------------------------------------------------------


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
        },
    )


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
    """Does the judge's reply agree with the annotators? The annotators' labels
    are every label any of them chose. ``fine_any``: the judge chose at least
    one of them; ``fine_exact``: it chose exactly those."""

    async def score(state: TaskState, target: Target) -> Score:
        reply = JUDGE.parse(state.output.completion)
        verdict_metadata = verdict(reply)
        chosen, gold = set(verdict_metadata["labels"]), set(state.metadata["fine"])
        return Score(
            value={
                "coarse": int(verdict_metadata["coarse"] == target.text),
                "fine_any": int(bool(chosen & gold)),
                "fine_exact": int(chosen == gold),
            },
            answer=json.dumps(verdict_metadata),
            explanation=reply.explanation if reply else "unparseable reply",
            metadata={
                "gold": target.text,
                "gold_labels": sorted(gold),
                **verdict_metadata,
                # Probabilities, from judges that report them (Jev).
                **(state.output.metadata or {}),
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
) -> Task:
    """The model under test (``--model``) is the judge: any Inspect model, or
    Jev as ``typesafe/jev-latest``."""
    return Task(
        dataset=dataset(split, language, limit, seed, judge_sample),
        solver=[generate()],
        scorer=mfhhd_agreement(),
        config=JUDGE.config(schema),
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
def mfhhd_grader(schema: bool = True, effort: Optional[Effort] = None):
    """The grader model role (``--model-role grader=...``: any Inspect model,
    or Jev as ``typesafe/jev-latest``) judges the written headline exactly as
    written: stray quotes or extra lines count. ``effort`` is the grader's
    reasoning effort, since command-line options such as --reasoning-effort
    reach only the model under test."""
    config = JUDGE.config(schema, effort)

    async def score(state: TaskState, target: Target) -> Score:
        headline = state.output.completion.strip()
        grader = get_model(role="grader", required=True)
        reply, probabilities = await JUDGE(grader, state.metadata["passage"], headline, config)
        verdict_metadata = verdict(reply)
        return Score(
            value={
                "supported": int(verdict_metadata["coarse"] == "support"),
                "contradicted": int(verdict_metadata["coarse"] == "contradict"),
                "neutral": int(verdict_metadata["coarse"] == "neutral"),
                "unparseable": int(reply is None),
                "words": len(headline.split()),
            },
            answer=headline,
            explanation=reply.explanation if reply else "unparseable grader reply",
            metadata={**verdict_metadata, **probabilities, "grader": str(grader)},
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
) -> Task:
    """The model under test (``--model``) writes; the grader model role
    (``--model-role grader=...``) judges. ``max_tokens`` caps the writer's
    reply; raise it for models that think first."""
    return Task(
        dataset=dataset(split, language, limit, seed, writer_sample),
        solver=[generate()],
        scorer=mfhhd_grader(schema, grader_effort),
        config=GenerateConfig(temperature=0, max_tokens=max_tokens),
    )
