"""What Inspect loads through HedBench's entry point: the two tasks, under
``hedbench/judge_agreement`` and ``hedbench/write_headlines``, and the
``typesafe`` model provider for Jev."""

from hedbench.jev import typesafe  # noqa: F401
from hedbench.tasks import judge_agreement, write_headlines  # noqa: F401
