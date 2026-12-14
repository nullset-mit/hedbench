"""The benchmark's plumbing, with Inspect's mock model: no API calls."""

import json
import sys
from collections import Counter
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
        tasks.write_headlines(limit=4, grade="mfhhd"),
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






def test_mfhhd_questions_are_the_coarse_choice_and_a_yes_no_per_label():
    from hedbench.proba_questions import QUESTIONS

    assert list(QUESTIONS)[0] == "coarse"
    assert set(QUESTIONS) - {"coarse"} == set(get_args(judge.Label))
    assert QUESTIONS["coarse"].criteria == judge.COARSE_CRITERIA  # type: ignore[union-attr]


def test_answers_become_a_verdict_and_hedbench_probabilities():
    from inspect_proba import Answers, ChoiceAnswer, YesNoAnswer

    from hedbench.proba_questions import probabilities_from_answers, verdict_from_answers

    answers = Answers(
        method="verbalized",
        answers={
            "coarse": ChoiceAnswer(
                choice="neutral",
                confidence=0.6,
                probabilities={"support": 0.3, "neutral": 0.6, "contradict": 0.1},
            ),
            "off_topic": YesNoAnswer(probability=0.7),
            "match": YesNoAnswer(probability=0.2),
        },
    )
    assert verdict_from_answers(answers) == {"coarse": "neutral", "labels": ["off_topic"]}
    probabilities = probabilities_from_answers(answers)
    assert probabilities["coarse_probabilities"]["neutral"] == 0.6
    assert probabilities["label_probabilities"] == {"off_topic": 0.7, "match": 0.2}


def test_judge_agreement_records_verbalized_probabilities(tmp_path):
    if download.get_file_errors():
        pytest.skip("MFHHD not downloaded")
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    reply = json.dumps(
        {
            "coarse": {"support": 0.2, "neutral": 0.7, "contradict": 0.1},
            **dict.fromkeys(get_args(judge.Label), 0.2),
            "explanation": "x",
        }
    )
    model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("m", reply)] * 2)
    log = inspect_eval(
        tasks.judge_agreement(limit=2, elicit="verbalized"),
        model=model,
        log_dir=str(tmp_path),
        display="none",
    )[0]
    assert log.status == "success" and log.samples, log.error
    metadata = next(iter((log.samples[0].scores or {}).values())).metadata or {}
    assert metadata["coarse"] == "neutral" and metadata["method"] == "verbalized"
    assert metadata["coarse_probabilities"]["neutral"] == pytest.approx(0.7)


def test_jev_judges_through_the_native_method(tmp_path, monkeypatch):
    """Jev as ``typesafe/jev-latest`` with elicit=native: it receives the
    article and headline as its state, and its probabilities reach the score."""
    if download.get_file_errors():
        pytest.skip("MFHHD not downloaded")
    from types import SimpleNamespace

    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model
    from inspect_proba.providers import typesafe_api

    seen = []

    class FakeClient:
        def __init__(self, model):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def system_one(self, state, questions):
            seen.append(state)
            coarse = SimpleNamespace(
                choice="support",
                confidence=0.9,
                probabilities={"support": 0.9, "neutral": 0.08, "contradict": 0.02},
            )
            nouls = {name: SimpleNamespace(noul=0.1) for name in questions if name != "coarse"}
            return SimpleNamespace(model="jev-test", choices={"coarse": coarse}, nouls=nouls)

    monkeypatch.setenv("TYPESAFE_API_KEY", "test")
    monkeypatch.setattr(typesafe_api, "AsyncTypeSafeClient", FakeClient)
    log = inspect_eval(
        tasks.judge_agreement(limit=2, elicit="native"),
        model=get_model("typesafe/jev-latest"),
        log_dir=str(tmp_path),
        display="none",
    )[0]
    assert log.status == "success" and log.samples, log.error
    metadata = next(iter((log.samples[0].scores or {}).values())).metadata or {}
    assert metadata["coarse_probabilities"]["support"] == 0.9 and metadata["labels"] == []
    assert len(seen) == 2 and all(state["article"] and state["headline"] for state in seen)


def test_write_headlines_grader_can_state_probabilities(tmp_path):
    if download.get_file_errors():
        pytest.skip("MFHHD not downloaded")
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    reply = json.dumps(
        {
            "coarse": {"support": 0.1, "neutral": 0.2, "contradict": 0.7},
            **dict.fromkeys(get_args(judge.Label), 0.1),
            "direct_contradiction": 0.8,
            "explanation": "x",
        }
    )
    grader = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("m", reply)] * 2)
    log = inspect_eval(
        tasks.write_headlines(limit=2, grade="mfhhd", grader_elicit="verbalized"),
        model="mockllm/model",
        model_roles={"grader": grader},
        log_dir=str(tmp_path),
        display="none",
    )[0]
    assert log.status == "success" and log.samples, log.error
    score = log.samples[0].scores["mfhhd_grader"]  # type: ignore[index]
    assert score.value["contradicted"] == 1  # type: ignore[index]
    assert score.metadata["labels"] == ["direct_contradiction"]  # type: ignore[index]
    assert score.metadata["coarse_probabilities"]["contradict"] == pytest.approx(0.7)  # type: ignore[index]


def test_headline_accuracy_alpha_and_unanswered_pairs():
    from inspect_ai.scorer import SampleScore, Score

    from hedbench.headline_accuracy import ordinal_alpha, unanswered

    def scores(pairs):
        return [SampleScore(score=Score(value=0, metadata={"gold": g, "level": j})) for g, j in pairs]

    assert ordinal_alpha()(scores([(0, 0), (1, 1), (2, 2), (3, 3)])) == pytest.approx(1.0)
    # A judge that rates everything one level too high agrees less.
    assert ordinal_alpha()(scores([(0, 1), (1, 2), (2, 3), (3, 3)])) < 1.0
    assert unanswered()(scores([(0, 0), (1, None)])) == 0.5


def test_headline_accuracy_gold_covers_the_english_test_split():
    if download.get_file_errors():
        pytest.skip("MFHHD not downloaded")
    from hedbench.headline_accuracy import gold_dataset

    data = gold_dataset(None)
    assert len(data) == 1000 and {s.target for s in data} == {"0", "1", "2", "3"}
    balanced = gold_dataset(None, per_level=25)
    assert sorted(Counter(s.target for s in balanced).values()) == [25, 25, 25, 25]


def test_write_headlines_graded_for_headline_accuracy(tmp_path):
    if download.get_file_errors():
        pytest.skip("MFHHD not downloaded")
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    replies = ['{"reasoning": "", "headline_accuracy": "3"}', '{"reasoning": "", "headline_accuracy": "1"}',
               "not json"]
    grader = get_model("mockllm/model",
                       custom_outputs=[ModelOutput.from_content("mockllm/model", r) for r in replies])
    log = inspect_eval(tasks.write_headlines(limit=3), model="mockllm/model",
                       model_roles={"grader": grader}, log_dir=str(tmp_path), display="none")[0]
    levels = sorted((s.scores["headline_accuracy_grader"].metadata["level"] is None,
                     s.scores["headline_accuracy_grader"].metadata["level"]) for s in log.samples)
    assert [lv for _, lv in levels] == [1, 3, None]
    metrics = {k: v.value for s in log.results.scores for k, v in s.metrics.items()}
    assert metrics["mean_level"] == 2.0
