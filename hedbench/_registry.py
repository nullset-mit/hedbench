"""What Inspect loads through HedBench's entry point: the two tasks, under
``hedbench/judge_agreement`` and ``hedbench/write_headlines``. The probability
methods and the typesafe, ollama-native and hf-next-token providers come
from inspect-proba, which registers itself."""

from hedbench.tasks import judge_agreement, write_headlines  # noqa: F401
