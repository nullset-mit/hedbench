"""MFHHD's question as inspect-proba typed questions, and how their answers
turn back into HedBench's verdicts.

The coarse verdict is a Choice among support, neutral and contradict; each
fine-grained label is a YesNo built from the paper's definition. Every
inspect-proba method (option, p_true, verbalized, sampled, stated_confidence,
native) asks these.
"""

from typing import Any, Dict, List

from inspect_proba import (
    Answers,
    Choice,
    Questions,
    YesNo,
    YesNoAnswer,
    YesNoCriteria,
)

from hedbench.judge import COARSE_CRITERIA, COARSE_INSTRUCTION, LABELS, label_instruction

LABEL_CRITERIA = YesNoCriteria(yes="The label applies.", no="The label does not apply.")


def mfhhd_questions(labels: List[dict] = LABELS) -> Questions:
    """The coarse Choice and one YesNo per fine-grained label."""
    questions: Dict[str, Choice | YesNo] = {
        "coarse": Choice(instructions=COARSE_INSTRUCTION, criteria=dict(COARSE_CRITERIA))
    }
    for label in labels:
        questions[label["label"]] = YesNo(
            instructions=label_instruction(label), criteria=LABEL_CRITERIA
        )
    return questions


QUESTIONS = mfhhd_questions()


def verdict_from_answers(answers: Answers, threshold: float = 0.5) -> Dict[str, Any]:
    """The verdict the answers imply: the chosen class (None if unanswered) and
    every label whose probability of applying reaches `threshold`."""
    coarse = answers.choice_answer("coarse")
    labels = [
        name
        for name, answer in answers.answers.items()
        if isinstance(answer, YesNoAnswer) and answer.says_yes(threshold)
    ]
    return {"coarse": coarse.choice if coarse else None, "labels": sorted(labels)}


def probabilities_from_answers(answers: Answers) -> Dict[str, Any]:
    """The answers' probabilities in the form HedBench's logs and analysis use:
    coarse_probabilities (absent when the method gives none), coarse_confidence,
    label_probabilities, and the method's diagnostics."""
    coarse = answers.choice_answer("coarse")
    out: Dict[str, Any] = {"method": answers.method, **answers.diagnostics}
    if coarse is not None:
        out["coarse_confidence"] = coarse.confidence
        if coarse.probabilities is not None:
            out["coarse_probabilities"] = coarse.probabilities
    out["label_probabilities"] = {
        name: answer.probability
        for name, answer in answers.answers.items()
        if isinstance(answer, YesNoAnswer)
    }
    return out
