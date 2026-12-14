"""What Inspect loads through HedBench's entry point: its tasks, under
``hedbench/headline_accuracy``, ``hedbench/rubric_questions``,
``hedbench/judge_agreement`` and ``hedbench/write_headlines``. The
probability methods and the typesafe provider come from inspect-proba, which
registers itself."""

from hedbench.headline_accuracy import headline_accuracy  # noqa: F401
from hedbench.headline_grading import headline_accuracy_grader  # noqa: F401
from hedbench.rubric_questions import rubric_questions  # noqa: F401
from hedbench.tasks import judge_agreement, write_headlines  # noqa: F401
