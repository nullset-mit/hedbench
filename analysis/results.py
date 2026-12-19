"""HedBench's results pages and summary figure:

- reports/judge_alpha.md: each judge's single answers against the gold levels
  (Krippendorff's ordinal alpha, exact, within one level, cost), 1,000 pairs.
- reports/writer_accuracy.md: each writer's 1,000 headlines as graded by Jev.
- reports/summary.png: one row per model, three panels with 95% intervals:
  judging alpha, probability skill (log loss scaled so Jev is 0 and uniform
  guessing 1, raw forecasts, best method per model), and writing accuracy.

The log-loss tables are reports/log_loss.md (analysis/log_loss_table.py).

Usage::

    python analysis/results.py ../runs/forecasts/<run>/out ...
"""

import argparse
import sys
from pathlib import Path

import krippendorff
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from inspect_ai.log import list_eval_logs, read_eval_log  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from log_loss_table import (  #w noqa: E402
    API,
    API_METHODS,
    METHODS,
    OPEN,
    find_log,
    load,
    logits,
    losses,
    skill,
)

from hedbench.headline_accuracy import gold_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BOOT = 1000
INK, MUTED, DOT, CI = "#1d1d1b", "#6b6b66", "#2a78d6", "#9ec5f4"

# name: (judge log folder under logs/judges, reasoning, price in/out/cache-write/cache-read per M)
API_JUDGES = {
    "Claude Sonnet 5.5": ("sonnet", "off", (2, 10, 2.5, 0.2)),
    "Gemini 4 Hydrogen": ("hydrogen_low", "low", (1.5, 7.5, 1.5, 1.5)),
    "gpt-6.1-terra": ("terra", "off", (1, 5, 1, 0.1)),
    "Claude Haiku 5.5": ("haiku", "off", (0.1, 0.5, 0.125, 0.01)),
    "gpt-6-luna": ("luna", "off", (0.1, 0.5, 0.1, 0.01)),
    "GLM 5.4": ("glm54", "low", (1.4, 4.4, 1.4, 1.4)),
    "DeepSeek V4.1 Flash": ("deepseek41flash", "off", (0.12, 0.69, 0.12, 0.12)),
    "GLM 5.3 Flash": ("glm53flash", "low", (0.15, 0.5, 0.15, 0.15)),
}
# Vast A100 time to download, load and answer once per pair (from the job logs), at ~$1/hr.
OPEN_JUDGE_COST = {"Qwen3.8-27B": 0.12, "Ministral 3 14B": 0.11, "Qwen3.5-9B": 0.09,
                   "Gemma 4 E2B": 0.05, "Qwen3-1.7B": 0.03}
# Qwen3.5-2B trained as a judge (in the judge repo): name: log folder under logs/judges_trained.
# SFT: LoRA on the option probabilities with log loss against Jev's level on MFHHD's training
# pairs; RL: PRDO (Brier score) from that SFT.
TRAINED_JUDGES = {"Qwen3.5-2B": "Qwen_Qwen3.5-2B", "Qwen3.5-2B + judge SFT": "judge-sft_Qwen3.5-2B",
                  "Qwen3.5-2B + judge SFT + RL": "judge-sft-rl_Qwen3.5-2B"}
TRAINED_LOGS = ROOT / "logs" / "judges_trained"
JEV_COST = 0.01  # ~250,000 input tokens at $0.042 per million; its runs report no tokens
# writer log name: display name; open writers' cost is their Vast time at $0.94/hr.
WRITERS = {"sonnet": "Claude Sonnet 5.5", "hydrogen_low": "Gemini 4 Hydrogen",
           "terra": "gpt-6.1-terra", "luna": "gpt-6-luna", "deepseek41flash": "DeepSeek V4.1 Flash",
           "haiku": "Claude Haiku 5.5", "glm54": "GLM 5.4", "glm53flash": "GLM 5.3 Flash",
           "open_Qwen_Qwen3.8-27B": "Qwen3.8-27B", "open_Qwen_Qwen3.5-9B": "Qwen3.5-9B",
           "open_google_gemma-4-E2B-it": "Gemma 4 E2B",
           "open_mistralai_Ministral-3-14B-Instruct-2512": "Ministral 3 14B",
           "open_Qwen_Qwen3-1.7B": "Qwen3-1.7B", "open_Qwen_Qwen3.5-2B": "Qwen3.5-2B",
           "open_writer-rl_Qwen3.5-2B-sft": "Qwen3.5-2B + writer SFT",
           "open_writer-rl_Qwen3.5-2B-rl_penalty": "Qwen3.5-2B + writer SFT + RL"}
OPEN_WRITER_COST = {"Qwen3.8-27B": 0.05, "Qwen3.5-9B": 0.03, "Gemma 4 E2B": 0.04,
                    "Ministral 3 14B": 0.05, "Qwen3-1.7B": 0.01,
                    "Qwen3.5-2B": 0.07, "Qwen3.5-2B + writer SFT": 0.07, "Qwen3.5-2B + writer SFT + RL": 0.07}


def tokens_cost(log: str, prices: tuple) -> float:
    usage = next(iter(read_eval_log(log, header_only=True).stats.model_usage.values()))
    p_in, p_out, p_write, p_read = prices
    return ((usage.input_tokens or 0) * p_in + (usage.output_tokens or 0) * p_out
            + (usage.input_tokens_cache_write or 0) * p_write
            + (usage.input_tokens_cache_read or 0) * p_read) / 1e6


def agreement(gold: list, judged: list, rng) -> dict:
    """Ordinal alpha with a bootstrap interval, exact and within-one shares, unanswered share."""
    data = np.array([gold, [np.nan if j is None else j for j in judged]], float)
    n = data.shape[1]
    alpha = krippendorff.alpha(reliability_data=data, level_of_measurement="ordinal")
    boots = [krippendorff.alpha(reliability_data=data[:, i], level_of_measurement="ordinal")
             for i in (rng.integers(0, n, n) for _ in range(BOOT))]
    answered = ~np.isnan(data[1])
    error = np.abs(data[0][answered] - data[1][answered])
    return {"alpha": alpha, "ci": (np.percentile(boots, 2.5), np.percentile(boots, 97.5)),
            "exact": np.sum(error == 0) / n, "within": np.sum(error <= 1) / n,
            "unanswered": 1 - answered.mean(), "n": n}


def judge_levels(logs: list, level_of) -> tuple:
    gold, judged = [], []
    for log in logs:
        for s in read_eval_log(log).samples:
            gold.append(int(s.target))
            judged.append(level_of(s))
    return gold, judged


def judges(outs: list, rng) -> dict:
    """Every judge's single-answer agreement with the gold levels on the 1,000 pairs."""
    rows = {}
    for name, (folder, reasoning, prices) in API_JUDGES.items():
        logs = [list_eval_logs(str(ROOT / "logs" / "judges" / f"{folder}_{part}"))[0]
                for part in ("per25", "rest900")]
        gold, judged = judge_levels(logs, lambda s: next(iter(s.scores.values())).metadata["level"])
        rows[name] = {**agreement(gold, judged, rng), "reasoning": reasoning,
                      "cost": f"${sum(tokens_cost(log, prices) for log in logs):.2f}"}
    jev_logs = [list_eval_logs(str(ROOT / "logs" / "judges" / f"jev_{part}"))[0]
                for part in ("per25", "rest900")]

    def jev(s, rounded):
        a = s.metadata["rubric_answers"]["reliability"]["answers"].get("headline_accuracy")
        return None if a is None else (int(a["score"] + 0.5) if rounded else a["level"])

    for label, rounded in (("Jev, rounded average level", True), ("Jev, most likely level", False)):
        gold, judged = judge_levels(jev_logs, lambda s, r=rounded: jev(s, r))
        rows[label] = {**agreement(gold, judged, rng), "reasoning": "n/a", "cost": f"~${JEV_COST:.2f}"}
    for name, folder in OPEN.items():
        log = find_log(outs, folder, "stated")
        gold, judged = judge_levels([log], lambda s: (
            (s.metadata["rubric_answers"]["reliability"]["answers"].get("headline_accuracy") or {})
            .get("level")))
        rows[name + " (open)"] = {**agreement(gold, judged, rng),
                                  "reasoning": "n/a" if "Ministral" in name else "off",
                                  "cost": f"~${OPEN_JUDGE_COST[name]:.2f}"}
    for name, folder in TRAINED_JUDGES.items():
        log = find_log([TRAINED_LOGS], folder, "stated")
        gold, judged = judge_levels([log], lambda s: (
            (s.metadata["rubric_answers"]["reliability"]["answers"].get("headline_accuracy") or {})
            .get("level")))
        rows[name + " (open)"] = {**agreement(gold, judged, rng), "reasoning": "off", "cost": "–"}
    return rows


def best_skill(outs: list, rng) -> dict:
    """Each model's best raw log-loss skill (Jev 0, uniform 1) over its methods, balanced 100."""
    keep = {s.id for s in gold_dataset(None, per_level=25)}
    jev = load(list_eval_logs(str(ROOT / "logs" / "judges" / "jev_per25"))[0], keep)
    jev_loss = dict(zip(sorted(jev), losses(np.array([jev[p][0] for p in sorted(jev)]),
                                            logits(np.array([jev[p][1] for p in sorted(jev)])))))
    found = {}
    for name, key in API.items():
        if key == "jev":
            continue
        for column, method in API_METHODS.items():
            log = list_eval_logs(str(ROOT / "logs" / "forecasts" / f"{key}_{method}_per25"))[0]
            found.setdefault(name, {})[column] = load(log, keep)
    for name, folder in OPEN.items():
        for method in METHODS:
            log = find_log(outs, folder, method)
            if log is not None:
                found.setdefault(name + " (open)", {})[method] = load(log, keep)
    for name, folder in TRAINED_JUDGES.items():
        for method in METHODS:
            log = find_log([TRAINED_LOGS], folder, method)
            if log is not None:
                found.setdefault(name + " (open)", {})[method] = load(log, keep)
    best = {"Jev": {"skill": 0.0, "ci": (0.0, 0.0), "method": "native"}}
    for name, methods in found.items():
        options = []
        for method, fc in methods.items():
            ids = sorted(fc)
            raw = losses(np.array([fc[p][0] for p in ids]), logits(np.array([fc[p][1] for p in ids])))
            s, lo, hi = skill(raw, np.array([jev_loss[p] for p in ids]), rng)
            options.append((s, lo, hi, method))
        s, lo, hi, method = min(options)
        best[name] = {"skill": s, "ci": (lo, hi), "method": method}
    return best


def writers() -> dict:
    rows = {}
    for stem, name in WRITERS.items():
        log = read_eval_log(str(ROOT / "logs" / "writers_graded_jev" / f"{stem}.eval"))
        scores = [s.scores["headline_accuracy_grader"] for s in log.samples]
        n = len(scores)
        levels = [s.metadata["level"] for s in scores if s.metadata["level"] is not None]
        k = sum(1 for lv in levels if lv == 3)
        p, z = k / n, 1.96  # Wilson interval for the share rated accurate
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        open_model = stem.startswith("open_")
        if open_model:
            cost = f"~${OPEN_WRITER_COST[name]:.2f}"
        else:
            prices = API_JUDGES[name][2]
            cost = f"${tokens_cost(str(next((ROOT / 'logs' / 'writers' / stem).glob('*.eval'))), prices):.2f}"
        rows[name + (" (open)" if open_model else "")] = {
            "accurate": p, "ci": (centre - half, centre + half), "level": np.mean([s.metadata["answer"]["score"] for s in scores
                                                              if s.metadata["answer"] is not None]),
            "words": np.mean([s.value["words"] for s in scores]),
            "over_14": np.mean([s.value["words"] > 14 for s in scores]), "n": n, "cost": cost}
    return rows


def judge_markdown(rows: dict) -> str:
    lines = ["| Judge | Reasoning | α vs gold [95% CI] | Exact | Within one level | Unanswered | Cost |",
             "|---|---|---|---|---|---|---|"]
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["alpha"]):
        lines.append(f"| {name} | {r['reasoning']} | **{r['alpha']:.2f}** [{r['ci'][0]:.2f}, "
                     f"{r['ci'][1]:.2f}] | {r['exact']:.0%} | {r['within']:.0%} | "
                     f"{r['unanswered']:.1%} | {r['cost']} |")
    return f"""# Judging: single answers against the gold levels

Each judge rates how accurately each of the 1,000 English MFHHD test headlines describes its
article excerpt (Reliability's headline-accuracy question: inaccurate, fairly inaccurate, fairly
accurate, accurate), giving one answer at temperature 0. Scored against HedBench's gold levels
(`hedbench/rubric/headline_accuracy_gold.json`) with Krippendorff's ordinal alpha (95% bootstrap
interval over pairs), the share of exact matches and of answers within one level. Unanswered
pairs count as wrong in exact and within-one, and are left out of alpha.

{chr(10).join(lines)}

- Opus 5.5, Gemini 4 Carbon and gpt-6.2-sol are not listed: the gold levels come from them.
- Reasoning: off where the model allows it; Hydrogen, GLM 5.4 and GLM 5.3 Flash cannot switch it
  off and ran at their lowest setting. GLM 5.3 Flash returned empty replies on about 5% of pairs.
- Jev (`typesafe/jev-latest`, `-T method=native`) gives a probability per level rather than one
  answer: its most likely level is what the task scores, and rounding its probability-weighted
  average level to the nearest level agrees better with the gold.
- The Qwen3.5-2B "judge SFT" rows were trained as judges on MFHHD's training pairs (not the
  writers of the same name): SFT is a LoRA on the option probabilities with log loss against
  Jev's level; RL is PRDO (Brier score) from that SFT. Their cost is not tracked. How, and what
  else was tried: [judge_training.md](judge_training.md).
- Open models ran on a rented A100 80 GB (Vast.ai, about $1 an hour) through vLLM 0.35 with
  thinking off; their single answer is the first turn of `stated_confidence` (one plain answer at
  temperature 0), and their cost is the GPU time to download, load and answer.
- API costs are each run's token counts at list prices (GLM and DeepSeek through Mistral,
  estimated); Jev's is estimated from the text sent ($0.042 per million input tokens).
- For scale, the three gold judges agree with each other at ordinal α = 0.83, and always answering
  "accurate" gets 49% exact.

Built by `analysis/results.py`.
"""


def writer_markdown(rows: dict) -> str:
    lines = ["| Writer | Rated accurate [95% CI] | Mean level (0–3) | Words | Over 14 words | Cost |",
             "|---|---|---|---|---|---|"]
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["accurate"]):
        lines.append(f"| {name} | **{r['accurate']:.1%}** [{r['ci'][0]:.1%}, {r['ci'][1]:.1%}] | "
                     f"{r['level']:.2f} | {r['words']:.1f} | {r['over_14']:.0%} | {r['cost']} |")
    return f"""# Writing: headline accuracy as graded by Jev

Each writer reads the excerpt of each of the 1,000 English MFHHD test articles and writes "one
neutral, informative headline of at most 14 words" (`hedbench/write_headlines`, temperature 0,
reasoning off where allowed). Jev grades each headline with the headline-accuracy question;
a headline counts as accurate when Jev's probability-weighted average level rounds to "accurate".
The mean level averages that probability-weighted level without rounding.
Intervals are Wilson 95% intervals.

{chr(10).join(lines)}

- Accuracy measures faithfulness, not usefulness: a vague headline can be fully accurate. The
  limit of 14 words is in the prompt but not scored; "Over 14 words" shows who ignores it.
- The two trained Qwen3.5-2B rows were post-trained on the headline task (SFT, then RL): how, and what else
  was tried, in [writer_training.md](writer_training.md).
- The writing logs keep each excerpt and headline (`logs/writers/`), so the headlines can be
  graded again by another judge without rewriting them:
  `inspect score <log> --scorer hedbench/headline_accuracy_grader --model-role grader=<judge>`.
- TODO: grade with a stronger judge too (about $3 for all 13,000 headlines with Claude Sonnet 5.5).
- Open models wrote on a rented A100 (about $0.94 an hour) through vLLM 0.35 with thinking off;
  their cost is their share of the GPU time. API costs are token counts at list prices.

Built by `analysis/results.py`.
"""


def figure(judge_rows: dict, skills: dict, writer_rows: dict, path: Path) -> None:
    names = [n for n, _ in sorted(judge_rows.items(), key=lambda kv: -kv[1]["alpha"])
             if n != "Jev, most likely level"]
    label = {n: ("Jev" if n.startswith("Jev") else n) for n in names}
    writers_only = [n for n, _ in sorted(writer_rows.items(), key=lambda kv: -kv[1]["accurate"])
                    if n not in label.values()]
    names += writers_only
    label |= {n: n for n in writers_only}
    panels = [
        ("Judging: ordinal α vs gold", lambda n: judge_rows.get(n), "alpha", (0.3, 1.0), False),
        ("Probabilities: log-loss skill\n(Jev = 0, uniform = 1; best method)",
         lambda n: skills.get(label[n]), "skill", (-0.3, 1.6), True),
        ("Writing: share rated accurate by Jev", lambda n: writer_rows.get(label[n]), "accurate",
         (0.7, 1.0), False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.42 * len(names) + 1.6), sharey=True,
                             layout="constrained")
    ys = np.arange(len(names))[::-1]
    for ax, (title, get, key, xlim, reverse) in zip(axes, panels):
        for y, name in zip(ys, names):
            r = get(name)
            if r is None:
                why = ("not a writer" if key == "accurate" else
                       "not run as a judge" if key == "alpha" else "no forecasts run")
                ax.text(np.mean(xlim), y, why, ha="center", va="center", color=MUTED, fontsize=8)
                continue
            lo, hi = r["ci"]
            ax.plot([lo, hi], [y, y], color=CI, lw=3, solid_capstyle="round")
            ax.plot(r[key], y, "o", color=DOT, ms=6, mec="white", mew=1.5)
            text = f"{r[key]:.0%}" if key == "accurate" else f"{r[key]:.2f}"
            end = hi if not reverse else lo
            if key == "skill" and "method" in r:
                text += f"\n{r['method']}"
            ax.annotate(text, (end, y), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8, color=MUTED,
                        ha="left")
        ax.set_xlim(*(xlim[::-1] if reverse else xlim))
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", color="#efeeea")
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
        if reverse:
            ax.set_xlabel("axis reversed: right is better", fontsize=8, color=MUTED)
    # Post-trained models on two lines: the base model, then what was added to it.
    two_lines = {n: label[n].replace(" (open)", "").replace(" + ", " (open)\n+ ", 1) if " + " in label[n]
                 else label[n] for n in names}
    axes[0].set_yticks(ys, [two_lines[n] for n in names])
    fig.suptitle("HedBench: judging, probabilities and writing, with 95% intervals", x=0.01,
                 ha="left", fontsize=12, color=INK)
    fig.savefig(path, dpi=150)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("outs", nargs="+", type=Path, help="out/ folders fetched from the Vast runs")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    judge_rows = judges(args.outs, rng)
    skills = best_skill(args.outs, rng)
    writer_rows = writers()
    (ROOT / "reports" / "judge_alpha.md").write_text(judge_markdown(judge_rows))
    (ROOT / "reports" / "writer_accuracy.md").write_text(writer_markdown(writer_rows))
    figure(judge_rows, skills, writer_rows, ROOT / "reports" / "summary.png")
    print(judge_markdown(judge_rows).split("\n\n")[2])
    print(writer_markdown(writer_rows).split("\n\n")[2])
    print({k: (round(v["skill"], 2), v["method"]) for k, v in skills.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
