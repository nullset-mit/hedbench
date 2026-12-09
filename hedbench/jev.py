"""Jev, TypeSafe AI's judging model, as an Inspect model: ``typesafe/<model>``.

Jev answers typed questions rather than chat, and returns a probability for
every answer. This provider asks it MFHHD's question about the passage and
headline in HedBench's judge messages: the coarse verdict as a choice among
support, neutral and contradict, and each fine-grained label as a yes/no
question built from the paper's definition, chosen when its probability of yes
is at least ``THRESHOLD``. It replies with the same JSON as a chat judge, and
puts the probabilities in the output's metadata, which the scorers copy into
each score.

It answers only HedBench's judge question, so use it where a judge is asked
for: ``--model typesafe/jev-latest`` in judge_agreement, or
``--model-role grader=typesafe/jev-latest`` in write_headlines. The package's
entry point registers it, so install HedBench (``pip install -e .``) first.
Needs ``TYPESAFE_API_KEY``. Models: ``jev-latest`` and ``jev-preview``.
"""

from typing import Any, Dict, List, Optional, Tuple

from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo
from typesafe_sdk import AsyncTypeSafeClient, Choice, Noul, TypeSafeError

from hedbench.judge import JUDGE, JudgeReply

THRESHOLD = 0.5

COARSE_CRITERIA = {
    "support": "The article fully supports the headline.",
    "neutral": "The article neither fully supports the headline nor directly contradicts it.",
    "contradict": "The article directly contradicts the headline.",
}


class JevJudge:
    """MFHHD's question as TypeSafe questions, asked of a Jev model."""

    def __init__(self, labels: List[dict], model: str = "jev-latest"):
        self.model = model
        self.questions = {
            "coarse": Choice(
                instructions="Judging only against the article text given, how does the "
                "article relate to the headline?",
                criteria=COARSE_CRITERIA,
            ),
            **{
                q["label"]: Noul(
                    instructions=f"Judging only against the article text given, does the "
                    f"label {q['label']} apply to the headline? It is one of eight labels for "
                    f"how a headline relates to its article, a {q['coarse']} label: "
                    f"{q['definition']}.",
                )
                for q in labels
            },
        }

    async def __call__(self, passage: str, headline: str) -> Tuple[Optional[JudgeReply], Dict]:
        """The reply and the probabilities behind it; (None, {}) if the API fails."""
        try:
            async with AsyncTypeSafeClient(model=self.model) as client:
                response = await client.system_one(
                    state={"article": passage, "headline": headline},
                    questions=self.questions,
                )
        except TypeSafeError:
            return None, {}
        coarse = response.choices["coarse"]
        label_probabilities = {name: answer.noul for name, answer in response.nouls.items()}
        reply = JudgeReply.model_validate(
            {
                "coarse": coarse.choice,
                "labels": [name for name, p in label_probabilities.items() if p >= THRESHOLD],
                "explanation": f"{response.model}: {coarse.choice} "
                f"(probability {coarse.probabilities[coarse.choice]:.2f})",
            }
        )
        probabilities = {
            "coarse_probabilities": dict(coarse.probabilities),
            "label_probabilities": label_probabilities,
        }
        return reply, probabilities


class TypeSafeAPI(ModelAPI):
    """Inspect's view of a Jev model: HedBench's judge messages in, the judge's
    JSON reply out."""

    def __init__(
        self,
        model_name: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ) -> None:
        super().__init__(model_name, base_url, api_key, ["TYPESAFE_API_KEY"], config)
        self.judge = JevJudge(JUDGE.labels, model_name)

    async def generate(
        self,
        input: List[ChatMessage],
        tools: List[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        inputs = next(
            (m.metadata for m in reversed(input) if m.metadata and "passage" in m.metadata), None
        )
        if inputs is None:
            raise ValueError(
                "typesafe models answer only HedBench's judge question: use them as the "
                "judge in judge_agreement or the grader in write_headlines"
            )
        reply, probabilities = await self.judge(inputs["passage"], inputs["headline"])
        output = ModelOutput.from_content(
            f"typesafe/{self.model_name}", reply.model_dump_json() if reply else ""
        )
        output.metadata = probabilities
        return output


@modelapi(name="typesafe")
def typesafe() -> type[ModelAPI]:
    return TypeSafeAPI
