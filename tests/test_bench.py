"""The benchmark's plumbing, with Inspect's mock model: no API calls."""

import math
import sys
from pathlib import Path
from typing import Any, get_args

import pytest

from hedbench import judge, metrics, questions, tasks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))

import download  # noqa: E402


def test_the_questions_file_holds_mfhhds_scheme():
    ids = [q["id"] for q in questions.load()["questions"]]
    assert ids[0] == "mfhhd.coarse" and len(ids) == 9
    assert [q["label"] for q in judge.JUDGE.labels] == list(get_args(judge.Label))


def test_load_rejects_a_broken_question(tmp_path):
    import yaml

    doc = yaml.safe_load(questions.YAML_PATH.read_text())
    doc["questions"].append(
        {"id": "nope.x", "source": "nope", "target": "tweet", "scale": {"type": "likert"}}
    )
    path = tmp_path / "q.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError) as e:
        questions.load(path)
    for word in ("unknown source", "target", "question or a definition", "scale"):
        assert word in str(e.value)


def test_the_judge_prompt_lists_every_mfhhd_label():
    for q in judge.JUDGE.labels:
        assert q["label"] in judge.JUDGE.prompt and q["definition"] in judge.JUDGE.prompt
    properties = judge.JUDGE.schema.json_schema.properties
    assert properties and properties["labels"].items
    assert set(properties["labels"].items.enum or []) == {q["label"] for q in judge.JUDGE.labels}


@pytest.mark.parametrize(
    "text, coarse",
    [
        ('{"coarse": "neutral", "labels": ["off_topic"], "explanation": "x"}', "neutral"),
        (
            'Here you go:\n```json\n{"coarse": "support", "labels": [], "explanation": ""}\n```',
            "support",
        ),
        ('{"coarse": "maybe", "labels": [], "explanation": ""}', None),  # not a coarse value
        ('{"coarse": "neutral", "labels": ["made_up"], "explanation": ""}', None),  # not a label
        ("no json at all", None),
    ],
)
def test_replies_parse_only_when_valid(text, coarse):
    check = judge.JUDGE.parse(text)
    assert (check.coarse if check else None) == coarse


def scores_from(rows):
    from inspect_ai.scorer import SampleScore, Score

    return [SampleScore(score=Score(value=0, metadata=m)) for m in rows]


def test_coarse_recall_is_per_class():
    rows = [
        {"gold": "support", "coarse": "support"},
        {"gold": "support", "coarse": "neutral"},
        {"gold": "neutral", "coarse": "neutral"},
        {"gold": "contradict", "coarse": None},  # unparseable
    ]
    scores = scores_from(rows)
    # Inspect types metrics by an older signature, hence Any.
    support: Any = metrics.support_recall()
    contradict: Any = metrics.contradict_recall()
    assert support(scores) == 0.5
    assert contradict(scores) == 0.0


def test_coarse_kappa_is_zero_for_a_judge_that_always_says_support():
    gold = ["support"] * 8 + ["neutral", "contradict"]
    always: Any = metrics.coarse_kappa()
    assert always(scores_from([{"gold": g, "coarse": "support"} for g in gold])) == 0.0
    assert always(scores_from([{"gold": g, "coarse": g} for g in gold])) == 1.0
    # Two of ten wrong: observed 0.8; chance (0.8*0.8 + 0.1*0.1 + 0.1*0.1) = 0.66
    mixed = [{"gold": g, "coarse": g} for g in gold[:8]] + [
        {"gold": "neutral", "coarse": "contradict"},
        {"gold": "contradict", "coarse": "neutral"},
    ]
    assert always(scores_from(mixed)) == pytest.approx((0.8 - 0.66) / (1 - 0.66))


def test_label_counts_are_tp_fp_fn_in_report_order():
    rows = [
        {"gold_labels": ["match"], "labels": ["match"]},
        {"gold_labels": ["match"], "labels": ["unsupported_additional_info"]},
        {"gold_labels": ["off_topic"], "labels": ["off_topic", "unsupported_additional_info"]},
        {"gold_labels": ["incorrect_number"], "labels": []},
    ]
    counts: Any = metrics.label_counts()
    got = counts(scores_from(rows))
    assert (got["match_tp"], got["match_fp"], got["match_fn"]) == (1, 0, 1)
    assert got["unsupported_additional_info_fp"] == 2
    assert got["incorrect_number_fn"] == 1
    assert list(got)[:3] == [
        "direct_contradiction_tp",
        "direct_contradiction_fp",
        "direct_contradiction_fn",
    ]


def test_report_order_covers_every_label():
    assert sorted(metrics.LABEL_REPORT_ORDER) == sorted(get_args(judge.Label))


def test_the_task_runs_end_to_end_on_a_mock_model(tmp_path):
    if download.get_file_errors():
        pytest.skip("MFHHD not downloaded")
    from inspect_ai import eval as inspect_eval

    log = inspect_eval(
        tasks.judge_agreement(limit=3),
        model="mockllm/model",
        log_dir=str(tmp_path),
        display="none",
    )[0]
    assert log.status == "success" and log.samples and len(log.samples) == 3
    first = log.samples[0].input
    assert isinstance(first, list) and first[0].role == "system"


def test_download_checks_sums(tmp_path):
    for name in download.FILE_DIGESTS:
        (tmp_path / name).write_text("{}")
    assert len(download.get_file_errors(tmp_path)) == 2


def test_write_headlines_runs_with_a_separate_grader(tmp_path):
    if download.get_file_errors():
        pytest.skip("MFHHD not downloaded")
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    grader = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(
                "mockllm/model",
                '{"coarse": "support", "labels": ["match"], "explanation": "ok"}',
            ),
            ModelOutput.from_content(
                "mockllm/model",
                '{"coarse": "contradict", "labels": ["direct_contradiction"], "explanation": "no"}',
            ),
            ModelOutput.from_content(
                "mockllm/model",
                '{"coarse": "neutral", "labels": ["off_topic"], "explanation": "unrelated"}',
            ),
            ModelOutput.from_content("mockllm/model", "invalid reply"),
        ],
    )
    log = inspect_eval(
        tasks.write_headlines(limit=4),
        model="mockllm/model",
        model_roles={"grader": grader},
        log_dir=str(tmp_path),
        display="none",
    )[0]
    assert log.status == "success" and log.samples, log.error
    values = [s.scores["mfhhd_grader"].value for s in log.samples if s.scores]
    assert all(isinstance(v, dict) for v in values) and len(values) == 4
    assert {v["supported"] for v in values if isinstance(v, dict)} == {0, 1}
    assert {v["contradicted"] for v in values if isinstance(v, dict)} == {0, 1}
    outcomes = ("supported", "neutral", "contradicted", "unparseable")
    for outcome in outcomes:
        assert sum(v[outcome] for v in values if isinstance(v, dict)) == 1
    for v in values:
        assert isinstance(v, dict) and sum(v[key] for key in outcomes) == 1
    first = log.samples[0]
    assert isinstance(first.input, list) and first.input[0].content == tasks.WRITER_PROMPT
    assert first.metadata["reference_headline"]


@pytest.mark.parametrize("limit", [0, -1])
def test_limit_must_be_positive(limit):
    with pytest.raises(ValueError, match="limit"):
        tasks.judge_agreement(limit=limit)


def test_metrics_with_undefined_denominators():
    from math import isnan

    scores = scores_from([{"gold": "support", "coarse": "support"}])
    kappa: Any = metrics.coarse_kappa()
    recall: Any = metrics.neutral_recall()
    counts: Any = metrics.coarse_class_counts()
    assert isnan(kappa(scores)) and isnan(kappa([]))
    assert isnan(recall(scores))
    assert counts(scores) == {"support_pairs": 1, "neutral_pairs": 0, "contradict_pairs": 0}


def test_jev_answers_become_a_judge_reply_with_probabilities(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from hedbench import jev

    class FakeClient:
        def __init__(self, model):
            self.model = model

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def system_one(self, state, questions):
            assert set(questions) == {"coarse", *get_args(judge.Label)}
            nouls = {name: SimpleNamespace(noul=0.1) for name in questions if name != "coarse"}
            nouls["incorrect_number"] = SimpleNamespace(noul=0.9)
            coarse = SimpleNamespace(
                choice="contradict",
                probabilities={"support": 0.05, "neutral": 0.15, "contradict": 0.8},
            )
            return SimpleNamespace(model="jev-test", choices={"coarse": coarse}, nouls=nouls)

    monkeypatch.setattr(jev, "AsyncTypeSafeClient", FakeClient)
    reply, probabilities = asyncio.run(jev.JevJudge(judge.JUDGE.labels)("passage", "headline"))
    assert reply is not None
    assert reply.coarse == "contradict" and reply.labels == ["incorrect_number"]
    assert probabilities["coarse_probabilities"]["contradict"] == 0.8
    assert probabilities["label_probabilities"]["incorrect_number"] == 0.9


def test_calibration_scores_on_a_known_forecast():
    sys.path.insert(0, str(ROOT / "analysis"))
    import calibration

    p = {"support": 0.5, "neutral": 0.3, "contradict": 0.2}
    assert calibration.log_loss(p, "support") == pytest.approx(-math.log(0.5))
    assert calibration.brier(p, "support") == pytest.approx(0.25 + 0.09 + 0.04)
    assert calibration.spherical(p, "support") == pytest.approx(0.5 / math.sqrt(0.38))
    perfect = {"support": 1.0, "neutral": 0.0, "contradict": 0.0}
    assert (
        calibration.brier(perfect, "support") == 0
        and calibration.spherical(perfect, "support") == 1
    )
    # A class the judge gave no probability is floored, so log loss stays finite.
    assert math.isfinite(calibration.log_loss(calibration.clip(perfect), "neutral"))


def test_typesafe_models_judge_through_inspect(tmp_path, monkeypatch):
    """Jev as an ordinary Inspect model: it reads the passage and headline from
    the judge's messages, and its probabilities reach the score."""
    if download.get_file_errors():
        pytest.skip("MFHHD not downloaded")
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from hedbench import jev

    seen = []

    async def fake_judge(self, passage, headline):
        seen.append((passage, headline))
        reply = judge.JudgeReply(coarse="support", labels=["match"], explanation="ok")
        return reply, {
            "coarse_probabilities": {"support": 0.9, "neutral": 0.08, "contradict": 0.02}
        }

    monkeypatch.setenv("TYPESAFE_API_KEY", "test")
    monkeypatch.setattr(jev.JevJudge, "__call__", fake_judge)
    log = inspect_eval(
        tasks.judge_agreement(limit=2),
        model=get_model("typesafe/jev-latest"),
        log_dir=str(tmp_path),
        display="none",
    )[0]
    assert log.status == "success" and log.samples, log.error
    scores = log.samples[0].scores or {}
    metadata = next(iter(scores.values())).metadata or {}
    assert metadata["coarse_probabilities"]["support"] == 0.9
    assert len(seen) == 2 and all(passage and headline for passage, headline in seen)


def test_typesafe_models_refuse_other_prompts():
    import asyncio

    from inspect_ai.model import ChatMessageUser, GenerateConfig

    from hedbench import jev

    api = jev.TypeSafeAPI("jev-latest", api_key="test")
    with pytest.raises(ValueError, match="only HedBench's judge question"):
        asyncio.run(api.generate([ChatMessageUser(content="hello")], [], "none", GenerateConfig()))
