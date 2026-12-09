"""The MFHHD judge: does this article passage support this headline?

``JUDGE`` asks MFHHD's question of any model: the coarse verdict (support,
neutral or contradict) and every fine-grained label that applies, with the
paper's definitions from rubric/questions.yaml.
"""

import re
from typing import List, Literal, Optional, Tuple

from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ResponseSchema,
)
from inspect_ai.util import json_schema
from pydantic import BaseModel, ValidationError

from hedbench import questions

Coarse = Literal["support", "neutral", "contradict"]
# The eight fine-grained labels; a test checks they match rubric/questions.yaml.
Label = Literal[
    "match",
    "unsupported_additional_info",
    "miss_important_info",
    "off_topic",
    "neither_support_nor_contradiction",
    "opinion_as_fact",
    "incorrect_number",
    "direct_contradiction",
]
Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class JudgeReply(BaseModel):
    """A judge's reply: the response schema, and what the judge's parse returns."""

    coarse: Coarse
    labels: List[Label]
    explanation: str


class MFHHDJudge:
    """MFHHD's question, as messages any model can be asked, with the settings
    to ask it and the parser for the reply. The prompt lists each label with
    the paper's definition, from rubric/questions.yaml."""

    def __init__(self, labels: List[dict]):
        self.labels = labels
        self.prompt = "\n".join(
            [
                "You check news headlines against the articles they head. You are given the "
                "opening of a news article and a headline. Decide whether the article fully "
                "supports the headline (support), directly contradicts it (contradict), or "
                "neither (neutral). Then choose every fine-grained label that applies:",
                "",
            ]
            + [f"- {q['label']} ({q['coarse']}): {q['definition']}" for q in labels]
            + [
                "",
                "Judge only against the article text given. Reply with JSON: "
                '{"coarse": "support" | "neutral" | "contradict", "labels": [...], '
                '"explanation": "one or two sentences"}.',
            ]
        )
        self.schema = ResponseSchema(
            name="headline_check",
            json_schema=json_schema(JudgeReply),
            strict=True,
        )

    def messages(self, passage: str, headline: str) -> List[ChatMessage]:
        return [
            ChatMessageSystem(content=self.prompt),
            # The metadata repeats the inputs for judges that take them as
            # data rather than text, such as Jev (the typesafe provider).
            ChatMessageUser(
                content=f"Article:\n{passage}\n\nHeadline: {headline}",
                metadata={"passage": passage, "headline": headline},
            ),
        ]

    def config(self, schema: bool = True, effort: Optional[Effort] = None) -> GenerateConfig:
        """``schema`` asks for structured output; turn it off for servers
        without it. ``effort`` is the judge's reasoning effort."""
        return GenerateConfig(
            temperature=0,
            max_tokens=600,
            reasoning_effort=effort,
            response_schema=self.schema if schema else None,
        )

    @staticmethod
    def parse(completion: str) -> Optional[JudgeReply]:
        """The reply, also when wrapped in prose or a code fence (servers
        without structured output); None if it holds no valid reply."""
        m = re.search(r"\{.*\}", completion or "", re.S)
        try:
            return JudgeReply.model_validate_json(m.group(0)) if m else None
        except ValidationError:
            return None

    async def __call__(
        self,
        model: Model,
        passage: str,
        headline: str,
        config: GenerateConfig,
    ) -> Tuple[Optional[JudgeReply], dict]:
        """The parsed reply, and the output's metadata, where a judge that
        reports probabilities (Jev) puts them."""
        out = await model.generate(self.messages(passage, headline), config=config)
        return self.parse(out.completion), out.metadata or {}


JUDGE = MFHHDJudge([q for q in questions.load()["questions"] if "label" in q])


def verdict(reply: Optional[JudgeReply]) -> dict:
    """A reply as score metadata: the coarse class (None if unparseable) and labels."""
    return {
        "coarse": reply.coarse if reply else None,
        "labels": sorted(set(reply.labels)) if reply else [],
    }
