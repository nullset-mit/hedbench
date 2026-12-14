"""New gold labels from the judges' headline accuracy, and a page to break the
ties by hand.

It also writes the package's copy of the gold levels,
hedbench/rubric/headline_accuracy_gold.json, which the headline_accuracy task
scores judges against.

A pair's gold level is the judges' level where all agree, or where two agree
and the third is one level away. The rest (the judges span two or more levels)
go on a page where a person picks the level; its votes download as JSON and
come back in with --votes.

Usage::

    python analysis/headline_accuracy_gold.py opus=<log.eval>,<log.eval> carbon=... sol=... \
        --out reports/headline_accuracy_gold.json --page reports/headline_accuracy_ties.html \
        [--votes headline_accuracy_votes.json]
"""

import argparse
import html
import json
from collections import Counter
from pathlib import Path

from inspect_ai.log import read_eval_log

from hedbench.data import DATA

GROUP, QUESTION = "reliability", "headline_accuracy"
PACKAGE_GOLD = Path(__file__).resolve().parents[1] / "hedbench" / "rubric" / "headline_accuracy_gold.json"
LEVELS = ["inaccurate", "fairly inaccurate", "fairly accurate", "accurate"]
GOLD = {"Yes": "support", "Maybe": "neutral", "No": "contradict"}


def judge_answers(paths: str) -> dict:
    """Each pair's headline-accuracy level and reasoning from one judge, across its logs."""
    found = {}
    for path in paths.split(","):
        for sample in read_eval_log(path, resolve_attachments=True).samples or []:
            stored = sample.metadata["rubric_answers"].get(GROUP, {}).get("answers", {})
            if QUESTION not in stored:
                continue
            reasoning = ""
            for event in sample.events:
                if event.event == "model" and f"{QUESTION}:" in str(event.input[-1].content):
                    try:
                        reasoning = json.loads(event.output.completion).get("reasoning", "")
                    except (json.JSONDecodeError, AttributeError):
                        reasoning = event.output.completion
            found[str(sample.id)] = {"level": stored[QUESTION]["level"], "reasoning": reasoning}
    return found


def resolved_level(levels: list[int]) -> int | None:
    """The agreed level: unanimous, or two agree and the third is one level away."""
    level, count = Counter(levels).most_common(1)[0]
    if count == len(levels):
        return level
    if count == len(levels) - 1 and max(levels) - min(levels) == 1:
        return level
    return None


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Headline accuracy ties</title>
<style>
:root { --bg: #fbfbfa; --card: #ffffff; --ink: #1d1d1b; --muted: #6b6b66; --rule: #e3e2de;
  --accent: #2a78d6; --accent-bg: #e8f1fc; --done: #1f6f43; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #161615; --card: #1f1f1d; --ink: #ecebe7; --muted: #a09f99; --rule: #34332f;
  --accent: #6da7ec; --accent-bg: #1c2a3d; --done: #6cc497; } }
:root[data-theme="dark"] { --bg: #161615; --card: #1f1f1d; --ink: #ecebe7; --muted: #a09f99;
  --rule: #34332f; --accent: #6da7ec; --accent-bg: #1c2a3d; --done: #6cc497; }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); margin: 0;
  font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 780px; margin: 0 auto; padding: 32px 16px 96px; }
h1 { font-size: 1.5rem; margin: 0 0 6px; }
.lede { color: var(--muted); margin: 0 0 12px; }
details.q { color: var(--muted); margin: 0 0 20px; font-size: 0.92rem; }
article { background: var(--card); border: 1px solid var(--rule); border-radius: 8px;
  padding: 20px; margin-bottom: 20px; }
article.decided { border-color: var(--done); }
.id { color: var(--muted); font-size: 0.85rem; }
.headline { font-size: 1.15rem; font-weight: 600; margin: 4px 0 12px; }
.passage { white-space: pre-wrap; margin: 0 0 10px; }
.title { color: var(--muted); font-size: 0.9rem; margin: 0 0 14px; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 8px 14px; margin: 0 0 16px;
  border-top: 1px solid var(--rule); padding-top: 14px; }
dt { font-weight: 600; }
dd { margin: 0; }
.level { font-weight: 600; }
.muted { color: var(--muted); font-size: 0.9rem; }
.vote { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.vote span { color: var(--muted); font-size: 0.9rem; margin-right: 4px; }
.vote button { font: inherit; font-size: 0.92rem; padding: 6px 12px; border-radius: 999px;
  border: 1px solid var(--rule); background: var(--card); color: var(--ink); cursor: pointer; }
.vote button[aria-pressed="true"] { background: var(--accent-bg); border-color: var(--accent);
  font-weight: 600; }
.bar { position: fixed; left: 0; right: 0; bottom: 0; background: var(--card);
  border-top: 1px solid var(--rule); padding: 10px 16px; }
.bar div { max-width: 780px; margin: 0 auto; display: flex; gap: 12px; align-items: center;
  flex-wrap: wrap; }
.bar button { font: inherit; padding: 6px 14px; border-radius: 6px; border: 1px solid var(--accent);
  background: var(--accent); color: #fff; cursor: pointer; }
.bar button.plain { background: var(--card); color: var(--ink); border-color: var(--rule); }
@media (max-width: 520px) { dl { grid-template-columns: 1fr; } dt { margin-top: 8px; } }
</style>
</head>
<body><main>
<h1>Break the headline-accuracy ties</h1>
<p class="lede">__LEDE__</p>
<details class="q"><summary>The question the judges answered</summary>
<p><b>Headline accuracy:</b> How accurate is the news's headline with the content of the news?
Rating for how accurately the story's headline describes the content of the story. Indicative of
clickbait.</p><p>Levels: inaccurate, quite inaccurate, quite accurate, accurate.</p></details>
__CARDS__
</main>
<div class="bar"><div>
  <strong id="count"></strong>
  <button id="download">Download votes (JSON)</button>
  <button id="copy" class="plain">Copy votes</button>
  <span class="muted" id="note"></span>
</div></div>
<script>
const PAIRS = __PAIRS__;
const LEVELS = __LEVELS__;
const KEY = "headline-accuracy-ties-v1";
let votes = {};
try { votes = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { votes = {}; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(votes)); } catch (e) {} }
function update() {
  document.querySelectorAll("article").forEach(card => {
    const id = card.dataset.id;
    card.classList.toggle("decided", id in votes);
    card.querySelectorAll(".vote button").forEach(b =>
      b.setAttribute("aria-pressed", String(votes[id] === Number(b.dataset.level))));
  });
  const n = PAIRS.filter(id => id in votes).length;
  document.getElementById("count").textContent = `${n} of ${PAIRS.length} decided`;
}
document.addEventListener("click", e => {
  const b = e.target.closest(".vote button");
  if (!b) return;
  const id = b.closest("article").dataset.id, level = Number(b.dataset.level);
  if (votes[id] === level) delete votes[id]; else votes[id] = level;
  save(); update();
});
function exported() {
  return JSON.stringify({question: "reliability.headline_accuracy", levels: LEVELS,
    votes: Object.fromEntries(PAIRS.filter(id => id in votes).map(id => [id, votes[id]]))}, null, 1);
}
document.getElementById("download").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([exported()], {type: "application/json"}));
  const a = Object.assign(document.createElement("a"), {href: url, download: "headline_accuracy_votes.json"});
  document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
});
document.getElementById("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(exported()); document.getElementById("note").textContent = "Copied."; }
  catch (e) { document.getElementById("note").textContent = "Copy failed; use Download."; }
});
update();
</script>
</body>
</html>
"""


def card(pair: str, row: dict, judges: dict) -> str:
    esc = html.escape
    rows = "".join(
        f'<dt>{esc(name)}</dt><dd><span class="level">{esc(LEVELS[answers[pair]["level"]])}</span>'
        f'<br>{esc(answers[pair]["reasoning"])}</dd>'
        for name, answers in judges.items()
    )
    buttons = "".join(f'<button data-level="{i}" aria-pressed="false">{esc(name)}</button>'
                      for i, name in enumerate(LEVELS))
    return (
        f'<article data-id="{esc(pair)}"><div class="id">Pair {esc(pair)} · MFHHD annotators said '
        f'{esc(GOLD[row["coarse_grained_class"]])}</div>'
        f'<div class="headline">{esc(row["label"])}</div>'
        f'<p class="passage">{esc(row["passage"])}</p>'
        f'<p class="title">Article\'s own title (not shown to the judges): {esc(row["title"])}</p>'
        f'<dl>{rows}</dl><div class="vote"><span>Your level:</span>{buttons}</div></article>'
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("judges", nargs="+", help="name=<log.eval>[,<log.eval>...]")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--page", type=Path, required=True)
    parser.add_argument("--votes", type=Path, help="votes downloaded from the page")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    rows = {str(r["exampleID"]): r for r in json.loads((DATA / f"all_{args.split}.json").read_text())}
    judges = {name: judge_answers(paths) for name, _, paths in (s.partition("=") for s in args.judges)}
    votes = json.loads(args.votes.read_text())["votes"] if args.votes else {}
    pairs = sorted(set.intersection(*(set(a) for a in judges.values())), key=int)
    gold, ties = {}, []
    for pair in pairs:
        levels = [answers[pair]["level"] for answers in judges.values()]
        level = resolved_level(levels)
        if level is not None:
            gold[pair] = {"level": level, "source": "judges"}
        elif pair in votes:
            gold[pair] = {"level": int(votes[pair]), "source": "manual"}
        else:
            ties.append(pair)
        if pair in gold:
            gold[pair]["judges"] = levels
            gold[pair]["mfhhd"] = GOLD[rows[pair]["coarse_grained_class"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "question": f"{GROUP}.{QUESTION}", "levels": LEVELS, "judges": list(judges),
        "rule": "unanimous, or two agree and the third is one level away; else a manual vote",
        "gold": gold, "unresolved": ties}, indent=1))
    # The package's copy: just each pair's gold level, for the headline_accuracy task.
    PACKAGE_GOLD.write_text(json.dumps({
        "question": f"{GROUP}.{QUESTION}", "levels": LEVELS, "split": args.split,
        "judges": list(judges), "levels_by_pair": {p: g["level"] for p, g in gold.items()}},
        indent=0) + "\n")
    undecided = [p for p in pairs if resolved_level([a[p]["level"] for a in judges.values()]) is None]
    lede = (f"{len(undecided)} of {len(pairs)} test pairs where the judges ({', '.join(judges)}) span "
            "two or more levels, so neither unanimity nor a two-to-one majority within one level "
            "settles the gold label. Pick a level for each; your choices are kept in this browser, "
            "and the bar at the bottom downloads them.")
    page = (PAGE.replace("__LEDE__", html.escape(lede))
            .replace("__CARDS__", "\n".join(card(p, rows[p], judges) for p in undecided))
            .replace("__PAIRS__", json.dumps(undecided)).replace("__LEVELS__", json.dumps(LEVELS)))
    args.page.write_text(page)
    counts = Counter(g["level"] for g in gold.values())
    print(f"gold for {len(gold)} pairs ({dict(sorted(counts.items()))}), {len(ties)} unresolved; "
          f"page with {len(undecided)} ties at {args.page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
