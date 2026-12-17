"""Every question in rubric/questions_all.yaml (this benchmark's rubric and four
papers' questions) as inspect-proba typed questions, and a task that asks them
all of MFHHD's pairs.

The questions are asked in groups, one request per group: each source's
questions together, with those that judge the headline alone (needs_article:
false) shown only the headline. A nominal question becomes a Choice, a binary
one a YesNo (yes is the scale's second value: "yes", 1 = requirement met, or
"framed"), and an ordinal one a Score whose levels are the scale's values in
order (rubric/questions_all.yaml's `values` map level numbers back to the
paper's: NewsBench's 1-3 scale is asked as levels 0-2). NewsBench's "instructions" question is left out: MFHHD's headlines
were written without instructions to follow. Questions marked `retired` are
not asked either: Reliability's five questions about the article, three of
which have headline versions (`adapted_from`).

    inspect eval hedbench/rubric_questions --model <model>
"""

import json
import random
from pathlib import Path
from typing import Any

import yaml
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import get_model
from inspect_ai.solver import Generate, TaskState, solver
from inspect_proba import ASK_BY_METHOD, AskSettings, Choice, Questions, Score, YesNo, YesNoCriteria

from hedbench.data import COARSE, DATA, dataset

YAML_PATH = Path(__file__).with_name("rubric") / "questions_all.yaml"
SKIPPED = {"newsbench.instructions"}
METADATA_KEY = "rubric_answers"


def instructions(q: dict) -> str:
    """The question as the model reads it: its name, question and definition."""
    parts = [q.get("name") or q.get("label", "").replace("_", " ").capitalize()]
    if q.get("question"):
        parts.append(q["question"])
    if q.get("definition"):
        parts.append(f"Definition: {q['definition']}")
    if not q.get("question"):
        binary = q["scale"]["type"] == "binary"
        parts.append(f"Does this apply to the {q['target']}?" if binary
                     else f"Rate the {q['target']} on this.")
    if q["target"] == "article":
        parts.append("(This question is about the article, not the headline.)")
    return " ".join(part.strip().rstrip(":") + ("" if part.endswith(("?", ".", ")")) else ".")
                    for part in parts if part)


def typed(q: dict):
    """One rubric question as a Choice, YesNo or Score."""
    scale = q["scale"]
    values, anchors = scale["values"], scale.get("anchors") or {}

    def meaning(value) -> str:
        """A level's description: its anchor, else its name (the level number is shown anyway)."""
        return anchors.get(value) or str(value)

    if scale["type"] == "nominal":
        return Choice(instructions=instructions(q), criteria={str(v): anchors.get(v) for v in values})
    if scale["type"] == "binary":
        no, yes = values
        if not anchors and (no, yes) == ("no", "yes"):
            return YesNo(instructions=instructions(q))
        return YesNo(instructions=instructions(q),
                     criteria=YesNoCriteria(yes=meaning(yes), no=meaning(no)))
    return Score(instructions=instructions(q), criteria=[meaning(v) for v in values])


def question_groups(path: Path = YAML_PATH) -> dict[str, dict]:
    """The questions in the groups they are asked in, each with whether it shows the article."""
    groups: dict[str, dict] = {}
    for q in yaml.safe_load(path.read_text())["questions"]:
        if q["id"] in SKIPPED or q.get("retired"):
            continue
        name = q["source"] + ("" if q["needs_article"] else "_headline_only")
        group = groups.setdefault(name, {"needs_article": q["needs_article"], "questions": {},
                                         "scales": {}})
        key = q["id"].split(".", 1)[1].lower()
        group["questions"][key] = typed(q)
        group["scales"][key] = q["scale"]["values"]
    return groups


def chosen_groups(names: str | list[str] | None) -> dict[str, dict]:
    """The named question groups (a list, or comma separated), or every group."""
    groups = question_groups()
    if not names:
        return groups
    # Inspect's -T already splits a comma-separated value into a list.
    wanted = [n.strip() for n in (names.split(",") if isinstance(names, str) else names)]
    unknown = sorted(set(wanted) - set(groups))
    if unknown:
        raise ValueError(f"unknown question groups {unknown}; known: {sorted(groups)}")
    return {n: groups[n] for n in wanted}


def rubric_sample(row: dict) -> Sample:
    return Sample(
        id=row["exampleID"],
        input=row["label"],
        target=row["coarse_grained_class"],
        metadata={"article": row["passage"], "headline": row["label"],
                  "language": row["language"]},
    )


def balanced_dataset(split: str, language: str, limit: int, seed: int) -> MemoryDataset:
    """`limit` pairs, as evenly as possible across the annotators' coarse classes."""
    rows = json.loads((DATA / f"all_{split}.json").read_text())
    if language != "all":
        rows = [r for r in rows if r["language"] == language]
    rng = random.Random(seed)
    classes = list(COARSE)
    chosen = []
    for index, coarse in enumerate(classes):
        wanted = limit // len(classes) + (index < limit % len(classes))
        pool = [r for r in rows if r["coarse_grained_class"] == coarse]
        chosen += rng.sample(pool, min(wanted, len(pool)))
    return MemoryDataset([rubric_sample(r) for r in chosen],
                         name=f"mfhhd-{split}-{language}-balanced")


@solver
def ask_rubric(groups: dict[str, dict], method: str, settings: AskSettings):
    """Ask every group of questions about the sample and store the answers by group."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        stored: dict[str, Any] = {}
        for name, group in groups.items():
            shown = {"headline": state.metadata["headline"]}
            if group["needs_article"]:
                shown = {"article": state.metadata["article"], **shown}
            questions: Questions = group["questions"]
            answers = await ASK_BY_METHOD[method](model, shown, questions, settings)
            stored[name] = answers.model_dump(mode="json")
        state.metadata[METADATA_KEY] = stored
        return state

    return solve


@task
def rubric_questions(
    split: str = "test",
    language: str = "en",
    limit: int | None = None,
    seed: int = 0,
    method: str = "sampled",
    runs: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 1500,
    balanced: bool = False,
    groups: str | list[str] | None = None,
    exclude_balanced: int | None = None,
    confidence_bins: int | None = None,
) -> Task:
    """Every rubric question about each MFHHD pair. By default one plain answer
    per question at temperature 0 (``method=sampled``, ``runs=1``); any
    inspect-proba method can be named instead. ``balanced`` with ``limit``
    samples the same number of pairs from each of the annotators' coarse
    classes (the remainder going to the first classes). ``groups`` names, comma
separated, the question groups to ask (default: all). ``exclude_balanced=N``
leaves out the pairs that ``balanced`` with ``limit=N`` (and the same seed)
would pick, so a later run can cover only the pairs an earlier one didn't.
``confidence_bins`` as for headline_accuracy."""
    settings = AskSettings(runs=runs, sampling_temperature=temperature, smoothing=0.0,
                           max_tokens=max_tokens, confidence_bins=confidence_bins)
    if balanced and limit is not None:
        data = balanced_dataset(split, language, limit, seed)
    else:
        data = dataset(split, language, limit, seed, rubric_sample)
    if exclude_balanced:
        done = {s.id for s in balanced_dataset(split, language, exclude_balanced, seed)}
        data = MemoryDataset([s for s in data if s.id not in done],
                             name=f"{data.name}-without-balanced{exclude_balanced}")
    return Task(
        dataset=data,
        solver=ask_rubric(chosen_groups(groups), method, settings),
    )
