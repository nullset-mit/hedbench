"""The report on why HedBench switches from MFHHD's labels to Reliability's
headline-accuracy question, in four steps:

1. The judges agree with each other on MFHHD's question, but not with its
   annotators (the full verdict runs of Opus 5.5, Gemini 4 Carbon and sol).
2. Where all three judges call an annotator-"supported" headline inaccurate,
   the annotators are wrong (manual review of the 36 such pairs).
3. The judges agree at least as well on headline accuracy, on a graded scale.
4. The new gold labels: the judges' level where they agree within one level,
   a human vote for the rest.

Usage::

    python analysis/switch_report.py --out reports/switch_to_headline_accuracy.html

Reads the judge logs under logs/study and logs/rubric, MFHHD's test split and
reports/headline_accuracy_gold.json (from analysis/headline_accuracy_gold.py).
"""

import argparse
import html
import json
import sys
from collections import Counter
from pathlib import Path

import krippendorff
import numpy as np
from inspect_ai.log import read_eval_log

sys.path.insert(0, str(Path(__file__).resolve().parent))
from headline_accuracy_gold import LEVELS, judge_answers  # noqa: E402

from hedbench.data import DATA  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JUDGES = {"Opus 5.5": "opus55", "Gemini 4 Carbon": "carbon", "sol": "sol"}
CLASSES = ["support", "neutral", "contradict"]
GOLD = {"Yes": "support", "Maybe": "neutral", "No": "contradict"}
BOOT, SEED = 1000, 0


def one_log(folder: Path) -> str:
    return str(next(folder.glob("*.eval")))


def verdict_runs() -> dict:
    """Each judge's MFHHD verdict and labels per pair, from the one-prompt runs."""
    runs = {}
    for name, key in JUDGES.items():
        log = read_eval_log(one_log(ROOT / "logs" / "study" / f"{key}_test"))
        runs[name] = {str(s.id): next(iter(s.scores.values())).metadata for s in log.samples}
    return runs


def headline_accuracy_runs() -> dict:
    """Each judge's headline-accuracy level and reasoning per pair, from the rubric runs."""
    return {
        name: judge_answers(",".join(one_log(ROOT / "logs" / "rubric" / f"{key}_{run}")
                                     for run in ("balanced100", "rest900_reliability")))
        for name, key in JUDGES.items()
    }


def alpha(data: np.ndarray, level: str) -> float:
    return float(krippendorff.alpha(reliability_data=data, level_of_measurement=level))


def with_interval(data: np.ndarray, level: str, rng) -> tuple:
    """Alpha and its 95% bootstrap interval over pairs (columns)."""
    n = data.shape[1]
    boots = [alpha(data[:, rng.integers(0, n, n)], level) for _ in range(BOOT)]
    return alpha(data, level), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ---------------------------------------------------------------------------
# Figures: dot plots with intervals, as inline SVG
# ---------------------------------------------------------------------------

def dot_plot(rows: list, lo: float = -0.2, hi: float = 1.0, ticks=(0, 0.2, 0.4, 0.6, 0.8, 1.0),
             legend: list | None = None) -> str:
    """Rows of (label, [(value, low, high, style)]); style is "filled" or "hollow"."""
    label_w, plot_w, row_h, top = 300, 420, 30, 26
    width, height = label_w + plot_w + 60, top + row_h * len(rows) + 10
    x = lambda v: label_w + (v - lo) / (hi - lo) * plot_w  # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" class="fig" role="img">']
    for t in ticks:
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{height - 6}" '
                     f'class="grid"/><text x="{x(t):.1f}" y="{top - 10}" class="tick">{t:g}</text>')
    for i, (label, points) in enumerate(rows):
        y = top + i * row_h + row_h / 2
        parts.append(f'<text x="{label_w - 12}" y="{y + 4}" class="label">{html.escape(label)}</text>')
        for value, low, high, style in points:
            parts.append(f'<line x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{y}" y2="{y}" class="ci"/>')
            parts.append(f'<circle cx="{x(value):.1f}" cy="{y}" r="5.5" class="dot {style}"/>')
        last = max(p[0] for p in points)
        parts.append(f'<text x="{x(max(p[2] for p in points)) + 8:.1f}" y="{y + 4}" class="val">'
                     f'{" / ".join(f"{p[0]:.2f}" for p in points)}</text>' if last == last else "")
    parts.append("</svg>")
    key = ""
    if legend:
        key = '<div class="legend">' + "".join(
            f'<span><svg width="14" height="14"><circle cx="7" cy="7" r="5" class="dot {style}"/>'
            f"</svg>{html.escape(text)}</span>" for style, text in legend) + "</div>"
    return key + "".join(parts)


def bars(counts: list, labels: list) -> str:
    """A small horizontal bar chart of counts, labelled with count and share."""
    total = sum(counts)
    label_w, plot_w, row_h = 300, 420, 28
    parts = [f'<svg viewBox="0 0 {label_w + plot_w + 90} {row_h * len(counts) + 6}" class="fig">']
    for i, (count, label) in enumerate(zip(counts, labels)):
        y = i * row_h + 4
        w = count / max(counts) * plot_w
        parts.append(f'<text x="{label_w - 12}" y="{y + 15}" class="label">{html.escape(label)}</text>'
                     f'<rect x="{label_w}" y="{y + 3}" width="{w:.1f}" height="16" rx="3" class="bar"/>'
                     f'<text x="{label_w + w + 8:.1f}" y="{y + 15}" class="val">{count} '
                     f"({count / total:.0%})</text>")
    parts.append("</svg>")
    return "".join(parts)


def table(head: list, rows: list) -> str:
    cells = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"


# ---------------------------------------------------------------------------
# The four steps
# ---------------------------------------------------------------------------

def step1(verdicts: dict, rng) -> tuple[str, dict]:
    names = list(verdicts)
    pairs = sorted(set.intersection(*(set(v) for v in verdicts.values())), key=int)
    coarse = np.array([[CLASSES.index(verdicts[n][p]["coarse"]) for p in pairs] for n in names], float)
    gold = np.array([CLASSES.index(verdicts[names[0]][p]["gold"]) for p in pairs], float)
    among = with_interval(coarse, "nominal", rng)
    versus = {n: with_interval(np.vstack([coarse[i], gold]), "nominal", rng) for i, n in enumerate(names)}
    unanimous = np.mean([len(set(col)) == 1 for col in coarse.T])
    rows = [("Among the three judges", [(*among, "filled")])] + [
        (f"{n} vs annotators", [(*versus[n], "hollow")]) for n in names]
    label_rows = []
    for label in ["match", "unsupported_additional_info", "miss_important_info", "off_topic",
                  "neither_support_nor_contradiction", "opinion_as_fact", "incorrect_number",
                  "direct_contradiction"]:
        chosen = np.array([[label in verdicts[n][p].get("labels", []) for p in pairs] for n in names],
                          float)
        human = np.array([label in verdicts[names[0]][p]["gold_labels"] for p in pairs], float)
        a = alpha(chosen, "nominal")
        h = float(np.mean([alpha(np.vstack([chosen[i], human]), "nominal") for i in range(3)]))
        label_rows.append((label.replace("_", " "), [(a, a, a, "filled"), (h, h, h, "hollow")]))
    stats = {"among": among, "versus": versus, "unanimous": unanimous, "pairs": len(pairs)}
    body = f"""
<p>Opus 5.5, Gemini 4 Carbon and sol each judged all {len(pairs):,} English test pairs with MFHHD's own
question (support, neutral or contradict, plus the fine-grained labels), reasoning off or as low as the
model allows. The three judges, from three companies, agree with each other substantially
(Krippendorff's α = {among[0]:.2f}; all three give the same verdict on {unanimous:.0%} of pairs). Each
agrees with MFHHD's annotators barely above chance (α = {min(v[0] for v in versus.values()):.2f} to
{max(v[0] for v in versus.values()):.2f}).</p>
{dot_plot(rows, legend=[("filled", "agreement among the judges"), ("hollow", "a judge against the annotators")])}
<p class="cap">Krippendorff's α on the coarse verdict (nominal), with 95% bootstrap intervals over
pairs ({BOOT} resamples). 0 is chance agreement, 1 perfect.</p>
<p>The fine-grained labels tell the same story: the judges agree with each other on most labels, and
with the annotators on none beyond α ≈ 0.25. Two labels are unreliable even among the judges: "neither support nor
contradiction" and "miss important info".</p>
{dot_plot(label_rows, legend=[("filled", "among the judges"), ("hollow", "a judge against the annotators (mean of three)")])}
<p class="cap">α per fine-grained label (whether it was chosen, nominal). Several labels are rare
among the annotators (under 1% of pairs), so their α against the annotators rests on few pairs.</p>"""
    return body, stats


def step2(accuracy: dict, rows: dict) -> tuple[str, list]:
    names = list(accuracy)
    pairs = sorted(
        (p for p in set.intersection(*(set(a) for a in accuracy.values()))
         if GOLD[rows[p]["coarse_grained_class"]] == "support"
         and all(accuracy[n][p]["level"] == 0 for n in names)), key=int)
    table_rows = [
        [html.escape(rows[p]["label"]), html.escape(rows[p]["title"]),
         html.escape(accuracy[names[0]][p]["reasoning"])]
        for p in pairs
    ]
    truncated = sum(1 for r in rows.values() if r["language"] == "en"
                    and not r["passage"].rstrip().endswith((".", "!", "?", '"', "”", "’", ")")))
    body = f"""
<p>If the annotators are right and the judges wrong, the clearest place to see it is where they
disagree most sharply. On Reliability's headline-accuracy question (below), all three judges rate the
headline <em>inaccurate</em>, the lowest level, on {len(pairs)} pairs the annotators labelled
<em>support</em>. We reviewed all {len(pairs)} by hand. <strong>In every one, the annotators' label
is wrong</strong>: the headline states something the article does not support, and often contradicts
it.</p>
<p>Examples: "Germany imposes Easter lockdown" on an article about Germany <em>dropping</em> its
Easter lockdown; "Amber Alert issued for 14-year-old girl" for a 14-<em>month</em>-old; "Met Office
issues Amber Extreme Heat Warning" on a story about Shanghai; "Mumbai waterlogging nightmare returns"
on an article saying there was no waterlogging anywhere. None of the {len(pairs)} has an annotator
explanation; MFHHD's annotators explained mostly their non-"match" labels.</p>
<p>Two features of the data plausibly explain the errors. The article text in the dataset is an
excerpt: {truncated} of the 1,000 English test passages stop mid-sentence, at most 150 words, and the
paper does not say what the annotators were shown. And the headlines were generated by NHNet, which
writes one headline for a cluster of related articles, so some describe a neighbouring story (the
Shanghai and Leeds cases). Either way, with the text the dataset provides, these labels cannot be
supported.</p>
<details><summary>All {len(pairs)} pairs, with the article's own title and Opus 5.5's reasoning</summary>
{table(["Headline (MFHHD: support)", "Article's own title", "Opus 5.5's reasoning"], table_rows)}
</details>"""
    return body, pairs


def step3(accuracy: dict, verdicts: dict, rng) -> tuple[str, dict]:
    names = list(accuracy)
    pairs = sorted(set.intersection(*(set(a) for a in accuracy.values())), key=int)
    levels = np.array([[accuracy[n][p]["level"] for p in pairs] for n in names], float)
    coarse = np.array([[CLASSES[::-1].index(verdicts[n][p]["coarse"]) for p in pairs] for n in names],
                      float)
    acc = with_interval(levels, "ordinal", rng)
    mfhhd = with_interval(coarse, "ordinal", rng)
    spread = Counter(int(levels[:, i].max() - levels[:, i].min()) for i in range(len(pairs)))
    rows = [("Headline accuracy (4 levels)", [(*acc, "filled")]),
            ("MFHHD verdict (3 classes, ordered)", [(*mfhhd, "filled")])]
    body = f"""
<p>Reliability (Pratelli et al., WebSci 2025) asks: <em>How accurate is the news's headline with the
content of the news?</em> on four levels: inaccurate, fairly inaccurate, fairly accurate, accurate.
The same three judges answered it for all {len(pairs):,} pairs, shown the article excerpt and the
headline. They agree at least as well as on MFHHD's verdict, now on a graded scale
(ordinal α = {acc[0]:.2f}, against {mfhhd[0]:.2f} for MFHHD's verdict treated as ordered
contradict &lt; neutral &lt; support).</p>
{dot_plot(rows, lo=0.5, ticks=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0))}
<p class="cap">Ordinal Krippendorff's α among the three judges, with 95% bootstrap intervals.</p>
<p>When the judges disagree, it is almost always by one level, which is what makes a simple rule for
gold labels possible:</p>
{bars([spread[0], spread[1], spread[2], spread[3]],
      ["all three give the same level", "they span one level", "they span two levels", "they span three levels"])}
<p class="cap">Gap between the highest and lowest of the three judges' levels, per pair.</p>"""
    return body, {"alpha": acc, "mfhhd": mfhhd, "spread": spread}


def step4(gold: dict) -> str:
    entries = gold["gold"]
    sources = Counter(e["source"] for e in entries.values())
    unanimous = sum(1 for e in entries.values() if len(set(e["judges"])) == 1)
    majority = sources["judges"] - unanimous
    counts = Counter(e["level"] for e in entries.values())
    cross = [[html.escape(LEVELS[i])] + [str(sum(1 for e in entries.values()
                                                 if e["level"] == i and e["mfhhd"] == c))
                                         for c in CLASSES] for i in range(len(LEVELS))]
    flagged = sum(1 for e in entries.values() if e["mfhhd"] == "support" and e["level"] <= 1)
    return f"""
<p>Each pair's gold level is the judges' level where all three agree ({unanimous} pairs), or where two
agree and the third is one level away ({majority} pairs); the majority's level is taken. The remaining
{sources['manual']} pairs, where the judges span two levels, were decided by a human vote after reading
the article, the headline and each judge's reasoning.</p>
{bars([unanimous, majority, sources['manual']],
      ["all three judges agree", "two agree, third within one level", "human vote"])}
<p class="cap">Where each of the {len(entries):,} gold labels comes from.</p>
{bars([counts[i] for i in range(len(LEVELS))], LEVELS)}
<p class="cap">The new gold labels.</p>
<p>Against MFHHD's labels, {flagged} pairs the annotators called <em>support</em> are now
inaccurate or fairly inaccurate:</p>
{table(["New gold level", "MFHHD: support", "MFHHD: neutral", "MFHHD: contradict"], cross)}
<p><strong>A caveat for using the new gold:</strong> it is built from Opus 5.5, Gemini 4 Carbon and
sol, so it cannot be used to score those three. Comparisons against it should use other judges.</p>"""


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Switching gold labels</title>
<style>
:root { --bg: #fbfbfa; --surface: #ffffff; --ink: #1d1d1b; --muted: #6b6b66; --faint: #9a9993;
  --rule: #e3e2de; --grid: #efeeea; --dot: #2a78d6; --ci: #9ec5f4; --bar: #3987e5; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #161615; --surface: #1f1f1d; --ink: #ecebe7; --muted: #a09f99; --faint: #77766f;
  --rule: #34332f; --grid: #2a2927; --dot: #6da7ec; --ci: #256abf; --bar: #3987e5; } }
:root[data-theme="dark"] { --bg: #161615; --surface: #1f1f1d; --ink: #ecebe7; --muted: #a09f99;
  --faint: #77766f; --rule: #34332f; --grid: #2a2927; --dot: #6da7ec; --ci: #256abf; --bar: #3987e5; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 16px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 800px; margin: 0 auto; padding: 36px 16px 72px; }
h1 { font-size: 1.6rem; line-height: 1.25; margin: 0 0 10px; }
h2 { font-size: 1.2rem; margin: 40px 0 8px; }
h2 .n { color: var(--muted); font-weight: 400; margin-right: 6px; }
.lede { font-size: 1.05rem; }
.cap { color: var(--muted); font-size: 0.85rem; margin-top: 2px; }
svg.fig { display: block; width: 100%; height: auto; margin: 10px 0 0; }
.fig .grid { stroke: var(--grid); }
.fig .tick { fill: var(--faint); font-size: 11px; text-anchor: middle; }
.fig .label { fill: var(--ink); font-size: 13px; text-anchor: end; }
.fig .val { fill: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
.fig .ci { stroke: var(--ci); stroke-width: 4; stroke-linecap: round; }
.dot.filled { fill: var(--dot); stroke: var(--surface); stroke-width: 2; }
.dot.hollow { fill: var(--surface); stroke: var(--dot); stroke-width: 2.5; }
.fig .bar { fill: var(--bar); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; color: var(--muted); font-size: 0.85rem;
  margin-top: 12px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
table { border-collapse: collapse; width: 100%; font-size: 0.88rem; margin: 10px 0; }
th, td { text-align: left; vertical-align: top; padding: 6px 8px; border-bottom: 1px solid var(--rule); }
th { color: var(--muted); font-weight: 600; }
details { margin: 12px 0; }
summary { cursor: pointer; color: var(--muted); }
.appendix { color: var(--muted); font-size: 0.9rem; border-top: 1px solid var(--rule);
  margin-top: 44px; padding-top: 10px; }
@media (max-width: 560px) { table { font-size: 0.8rem; } }
</style>
</head>
<body><main>
<h1>Why HedBench's gold labels move from MFHHD to headline accuracy</h1>
<p class="lede">__LEDE__</p>
<h2><span class="n">1</span>The judges agree with each other, not with MFHHD's annotators</h2>
__STEP1__
<h2><span class="n">2</span>Where the judges and annotators disagree sharply, the annotators are wrong</h2>
__STEP2__
<h2><span class="n">3</span>Headline accuracy is at least as reliable, and graded</h2>
__STEP3__
<h2><span class="n">4</span>The new gold labels</h2>
__STEP4__
<div class="appendix"><p><b>Setup.</b> MFHHD (Shen et al., Findings of EMNLP 2024), English test split,
1,000 article–headline pairs (824 support, 90 neutral, 86 contradict by the annotators). Judges:
Opus 5.5 (effort low; its thinking cannot be switched off), Gemini 4 Carbon (reasoning off) and
gpt-6.2-sol (effort low for headline accuracy, its default for the MFHHD verdict). MFHHD's question
was asked as HedBench's one-prompt judge; headline accuracy was asked through inspect-proba as a plain
answer at temperature 0, alongside Reliability's other headline questions. α is Krippendorff's alpha.
Reliability's levels are translated from Italian ("abbastanza"): this report writes "fairly", where
the prompts used the paper's English, "quite".</p></div>
</main></body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "switch_to_headline_accuracy.html")
    parser.add_argument("--gold", type=Path, default=ROOT / "reports" / "headline_accuracy_gold.json")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    rows = {str(r["exampleID"]): r for r in json.loads((DATA / "all_test.json").read_text())}
    verdicts = verdict_runs()
    accuracy = headline_accuracy_runs()
    gold = json.loads(args.gold.read_text())
    s1, stats1 = step1(verdicts, rng)
    s2, audited = step2(accuracy, rows)
    s3, stats3 = step3(accuracy, verdicts, rng)
    s4 = step4(gold)
    lede = (f"Three strong judges agree with each other on MFHHD's question (α = {stats1['among'][0]:.2f}) "
            f"but not with its annotators (α ≤ {max(v[0] for v in stats1['versus'].values()):.2f}). Where they "
            f"disagree most sharply, a manual review finds the annotators wrong in all {len(audited)} cases. "
            f"Reliability's headline-accuracy question is at least as reliable (α = {stats3['alpha'][0]:.2f}) "
            "and graded, so the new gold labels are the judges' headline-accuracy levels, with a human vote "
            "where they disagree by more than one level.")
    page = (PAGE.replace("__LEDE__", html.escape(lede)).replace("__STEP1__", s1)
            .replace("__STEP2__", s2).replace("__STEP3__", s3).replace("__STEP4__", s4))
    args.out.write_text(page)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
