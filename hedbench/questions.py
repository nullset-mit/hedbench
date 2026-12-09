"""Load and check ``rubric/questions.yaml``, the benchmark's machine-readable questions.

Each question looks about like this:

- id: str
  source: str
  label: str
  target: "headline" | "article"
  definition: str
  scale:
    type: "binary" | "ordinal" | "nominal"

    python -m hedbench.questions     # check the file and list the questions
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import yaml

YAML_PATH = Path(__file__).with_name("rubric") / "questions.yaml"
SCALE_TYPES = {"binary", "ordinal", "nominal"}
TARGETS = {"headline", "article"}


def validate(q: dict, seen: set, sources: dict) -> tuple[str, List[str]]:
    """Every problem with the question, or none."""
    qid = q.get("id", "?")
    problems = []
    if qid in seen:
        problems.append(f"{qid}: duplicate id")
    if q.get("source") not in sources:
        problems.append(f"{qid}: unknown source {q.get('source')!r}")
    elif not qid.startswith(q["source"] + "."):
        problems.append(f"{qid}: id does not start with its source")
    if q.get("target") not in TARGETS:
        problems.append(f"{qid}: target must be one of {sorted(TARGETS)}")
    if not (q.get("question") or q.get("definition")):
        problems.append(f"{qid}: needs a question or a definition")
    scale = q.get("scale") or {}
    if scale.get("type") not in SCALE_TYPES or not scale.get("values"):
        problems.append(f"{qid}: scale needs a type in {sorted(SCALE_TYPES)} and values")
    for a in scale.get("anchors") or {}:
        if a not in scale.get("values", []):
            problems.append(f"{qid}: anchor {a!r} is not one of the scale's values")
    return qid, problems


def load(path: Path = YAML_PATH) -> dict:
    """Validate each question and return the validated document."""
    doc = yaml.safe_load(Path(path).read_text())
    problems, seen = [], set()
    for q in doc.get("questions", []):
        qid, new_problems = validate(q, seen, doc.get("sources", {}))
        seen.add(qid)
        problems.extend(new_problems)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return doc


def main() -> int:
    doc = load()
    for q in doc["questions"]:
        scale = q["scale"]
        print(f"{q['id']:40} {q['target']:8} {scale['type']:8} {scale['values']}")
    print(f"{len(doc['questions'])} questions from {len(doc['sources'])} sources: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
