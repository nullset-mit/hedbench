"""Markdown tables of log-loss skill for every judge x elicitation method on the
balanced 100 pairs (25 per gold level), scaled so that Jev scores 0 and uniform
guessing scores 1: raw forecasts, and forecasts temperature-scaled by two-fold
cross-validation.

API judges' forecasts come from logs/judges/jev_per25 and logs/forecasts/*_per25;
open models' from their Vast runs' logs.

Usage::

    python analysis/log_loss_table.py ../runs/forecasts/<run>/out ... --out reports/log_loss.md
"""

import argparse
from pathlib import Path

import numpy as np
from inspect_ai.log import list_eval_logs, read_eval_log
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

from hedbench.headline_accuracy import gold_dataset

ROOT = Path(__file__).resolve().parents[1]
LEVELS, FLOOR, BOOT = 4, 0.001, 1000
METHODS = ["sampled", "verbalized", "stated", "option", "p_true"]
API = {
    "Jev": "jev",
    "Claude Haiku 5.5": "haiku",
    "DeepSeek V4.1 Flash": "deepseek41flash",
    "gpt-6-luna": "luna",
    "GLM 5.3 Flash": "glm53flash",
}
API_METHODS = {"sampled": "sampled10", "verbalized": "verbalized", "stated": "stated"}
OPEN = {
    "Qwen3.8-27B": "Qwen_Qwen3.8-27B",
    "Ministral 3 14B": "mistralai_Ministral-3-14B-Instruct-2512",
    "Qwen3.5-9B": "Qwen_Qwen3.5-9B",
    "Gemma 4 E2B": "google_gemma-4-E2B-it",
    "Qwen3-1.7B": "Qwen_Qwen3-1.7B",
}
UNIFORM = float(np.log(LEVELS))


def find_log(outs: list, folder: str, method: str) -> str | None:
    """The finished log for one model and method, from any of the Vast runs' out/ folders."""
    for out in outs:
        path = out / folder / method
        logs = list_eval_logs(str(path)) if path.exists() else []
        if logs and read_eval_log(logs[0], header_only=True).status == "success":
            return logs[0]
    return None


def load(log_path: str, keep: set) -> dict:
    """Each kept pair's (gold level, forecast); unanswered pairs are left out."""
    found = {}
    for sample in read_eval_log(log_path).samples or []:
        if str(sample.id) not in keep:
            continue
        answer = sample.metadata["rubric_answers"]["reliability"]["answers"].get(
            "headline_accuracy"
        )
        if answer is None:
            continue
        if answer.get("probabilities"):
            p = np.array([answer["probabilities"][str(k)] for k in range(LEVELS)], float)
        else:  # stated confidence: the rest spread evenly over the other levels
            p = np.full(LEVELS, (1 - answer["confidence"]) / (LEVELS - 1))
            p[answer["level"]] = answer["confidence"]
        found[str(sample.id)] = (int(sample.target), p / p.sum())
    return found


def logits(p: np.ndarray) -> np.ndarray:
    floored = np.maximum(p, FLOOR)
    return np.log(floored / floored.sum(axis=-1, keepdims=True))


def losses(y: np.ndarray, z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Each pair's log loss after scaling the log-probabilities by 1/temperature."""
    return -log_softmax(z / temperature, axis=1)[np.arange(len(y)), y]


def fit_temperature(y: np.ndarray, z: np.ndarray) -> float:
    result = minimize_scalar(
        lambda log_t: losses(y, z, np.exp(log_t)).mean(),
        bounds=(np.log(0.05), np.log(50)),
        method="bounded",
    )
    return float(np.exp(result.x))


def cross_validated_losses(y: np.ndarray, z: np.ndarray, folds: np.ndarray) -> tuple:
    """Each pair's log loss with a temperature fitted on the other fold, and the two temperatures."""
    out, temps = np.empty(len(y)), []
    for fold in (0, 1):
        held = folds == fold
        t = fit_temperature(y[~held], z[~held])
        out[held] = losses(y[held], z[held], t)
        temps.append(t)
    return out, temps


def two_folds(ids: list, gold: dict) -> dict:
    """Pairs split in half within each gold level, alternating in id order."""
    folds = {}
    for level in range(LEVELS):
        for k, pair in enumerate(sorted((p for p in ids if gold[p] == level), key=int)):
            folds[pair] = k % 2
    return folds


def skill(judge: np.ndarray, jev: np.ndarray, rng) -> tuple:
    """(judge - Jev) / (uniform - Jev), with a paired bootstrap interval over pairs."""
    point = (judge.mean() - jev.mean()) / (UNIFORM - jev.mean())
    boots = []
    for _ in range(BOOT):
        i = rng.integers(0, len(judge), len(judge))
        boots.append((judge[i].mean() - jev[i].mean()) / (UNIFORM - jev[i].mean()))
    return point, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def table(results: dict, which: str) -> str:
    lines = ["| Judge | Where | " + " | ".join(METHODS) + " |", "|" + "---|" * (len(METHODS) + 2)]
    for (name, where), cells in results.items():
        row = []
        for m in METHODS:
            if m not in cells:
                row.append("")
                continue
            s, lo, hi, n = cells[m][which]
            row.append(f"{s:.2f} [{lo:.2f}, {hi:.2f}]" + (f" (n={n})" if n < 100 else ""))
        lines.append(f"| {name} | {where} | " + " | ".join(row) + " |")
    lines.append("| *Uniform guessing* | – | " + " | ".join(["1.00"] * len(METHODS)) + " |")
    return "\n".join(lines)


def methods_figure(results: dict, path: Path) -> None:
    """Rows: elicitation methods; panels: raw and temperature-scaled skill. Each model is a
    small dot (API and open models in different colours); the large dot is the mean over the
    models that have that method. Jev (always 0) is left out."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"API": "#2a78d6", "open, Vast": "#eb6834"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, layout="constrained")
    ys = np.arange(len(METHODS))[::-1]
    for ax, (which, title) in zip(axes, (("raw", "No temperature scaling"),
                                         ("cv", "Temperature-scaled (two-fold cross-validation)"))):
        for y, method in zip(ys, METHODS):
            for where, offset in (("API", 0.17), ("open, Vast", -0.17)):
                values = [cells[method][which][0] for (judge, w), cells in results.items()
                          if w == where and judge != "Jev" and method in cells]
                for value in values:
                    ax.plot(min(value, 3.2), y + offset, "o", ms=4, color=colours[where], alpha=0.45)
                if values:
                    mean = float(np.mean(values))
                    ax.plot(min(mean, 3.2), y + offset, "D", ms=8, color=colours[where],
                            mec="#1d1d1b", mew=1)
                    ax.annotate(f"{mean:.2f}", (min(mean, 3.2), y + offset),
                                xytext=(0, 7 if offset > 0 else -11), textcoords="offset points",
                                fontsize=8, color="#1d1d1b", ha="center")
        ax.axvline(0, color="#9a9993", lw=1)
        ax.axvline(1, color="#9a9993", lw=1, ls="--")
        ax.set_xlim(3.3, -0.4)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("log-loss skill (Jev = 0, uniform = 1); axis reversed: right is better",
                      fontsize=8, color="#6b6b66")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0, colors="#6b6b66")
    axes[0].set_yticks(ys, METHODS)
    handles = [plt.Line2D([], [], marker="o", ls="", color=colours["API"], alpha=0.45,
                          label="API model (Haiku, DeepSeek, luna, GLM 5.3 Flash)"),
               plt.Line2D([], [], marker="D", ls="", color=colours["API"], mec="#1d1d1b",
                          label="mean of API models"),
               plt.Line2D([], [], marker="o", ls="", color=colours["open, Vast"], alpha=0.45,
                          label="open model (5 on Vast)"),
               plt.Line2D([], [], marker="D", ls="", color=colours["open, Vast"], mec="#1d1d1b",
                          label="mean of open models")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "outs", nargs="+", type=Path, help="out/ folders fetched from the Vast runs"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "log_loss.md")
    args = parser.parse_args()

    keep = {s.id for s in gold_dataset(None, per_level=25)}
    forecasts = {}
    for name, key in API.items():
        for column, method in API_METHODS.items():
            if key == "jev" and column != "stated":
                continue
            folder = (
                ROOT
                / "logs"
                / ("judges/jev_per25" if key == "jev" else f"forecasts/{key}_{method}_per25")
            )
            forecasts[(name, "API"), column] = load(list_eval_logs(str(folder))[0], keep)
    for name, folder in OPEN.items():
        for method in METHODS:
            log = find_log(args.outs, folder, method)
            if log is not None:
                forecasts[(name, "open, Vast"), method] = load(log, keep)

    jev = forecasts[("Jev", "API"), "stated"]
    gold = {pair: y for pair, (y, _) in jev.items()}
    folds = two_folds(sorted(gold), gold)
    jev_ids = sorted(jev, key=int)
    jev_y = np.array([gold[p] for p in jev_ids])
    jev_z = logits(np.array([jev[p][1] for p in jev_ids]))
    jev_raw = dict(zip(jev_ids, losses(jev_y, jev_z)))
    jev_cv_losses, jev_temps = cross_validated_losses(
        jev_y, jev_z, np.array([folds[p] for p in jev_ids])
    )
    jev_cv = dict(zip(jev_ids, jev_cv_losses))

    rng = np.random.default_rng(0)
    results, temperatures = {}, {}
    for (judge, method), found in forecasts.items():
        ids = sorted(found, key=int)
        y = np.array([found[p][0] for p in ids])
        z = logits(np.array([found[p][1] for p in ids]))
        raw = losses(y, z)
        cv, temps = cross_validated_losses(y, z, np.array([folds[p] for p in ids]))
        results.setdefault(judge, {})[method] = {
            "raw": (*skill(raw, np.array([jev_raw[p] for p in ids]), rng), len(ids)),
            "cv": (*skill(cv, np.array([jev_cv[p] for p in ids]), rng), len(ids)),
        }
        temperatures[judge[0], method] = temps

    temp_lines = "\n".join(
        f"| {j} | {m} | {t[0]:.2f} | {t[1]:.2f} |" for (j, m), t in temperatures.items()
    )
    text = f"""# Log-loss skill of judges' probability forecasts

How good each judge's probabilities for the headline-accuracy gold level are, by elicitation method,
on the balanced 100 test pairs (25 per gold level). Each cell is a **skill score on log loss,
rescaled so that Jev scores 0 and uniform guessing (25% on each level) scores 1**:

    (judge's log loss − Jev's log loss) / (log 4 − Jev's log loss)

Lower is better: below 0 beats Jev, above 1 is worse than knowing nothing. Jev's log loss is
{jev_raw and np.mean(list(jev_raw.values())):.3f} raw and {np.mean(list(jev_cv.values())):.3f} after
temperature scaling; log 4 = {UNIFORM:.3f}. Intervals are 95% paired bootstraps over pairs
(judge and Jev resampled together). A judge's unanswered pairs (n < 100) are left out, and Jev is
scored on the same pairs.

## Raw forecasts

{table(results, "raw")}

## Temperature-scaled forecasts (two-fold cross-validation)

Each judge's log-probabilities are divided by one temperature, fitted to minimise log loss.
To avoid fitting and scoring on the same pairs, the 100 pairs are split in half (alternating within
each gold level, so each half has 50 pairs, 12–13 per level). A temperature fitted on the first half
scores the second half, and one fitted on the second half scores the first. The two directions' losses
are then pooled, so every one of the 100 pairs is scored exactly once, always by a temperature fitted
without it. Jev is temperature-scaled the same way, so 0 is again Jev after scaling. A temperature
above 1 means the judge was overconfident.

{table(results, "cv")}

## By method, averaged over models

![Log-loss skill by elicitation method, raw and temperature-scaled](log_loss_methods.png)

Each row is an elicitation method. Small dots are single models and diamonds are means, kept
separate for the four API judges (blue) and the five open models (orange), since the two groups
differ in strength and option and p_true exist only for the open models. Values beyond 3.2 are
drawn at 3.2 (the means use the actual values). Jev (0 by definition) is left out.

## Methods

- **sampled**: 10 answers at temperature 1, vote shares smoothed by 0.5 per level.
- **verbalized**: the judge states a probability for each level.
- **stated**: the judge answers, then states its confidence; the rest is split evenly over the
  other three levels. Jev's entry is its own probabilities (`native`).
- **option**: the probability of each level's answer code as the first token, averaged over the
  given and reversed orders. Needs next-token probabilities, so open models only.
- **p_true**: each level proposed in turn, the probability of "True" read off and normalised.
  Open models only, for the same reason.
- Each probability is floored at {FLOOR} before taking logs. Open models ran on a rented A100
  through vLLM 0.35 with thinking off; API judges ran with reasoning off where allowed (GLM 5.3
  Flash at low).

<details><summary>Fitted temperatures (fold 1 → scores fold 2, fold 2 → scores fold 1)</summary>

| Judge | Method | Fitted on fold 1 | Fitted on fold 2 |
|---|---|---|---|
{temp_lines}

</details>

Built by `analysis/log_loss_table.py`.
"""
    methods_figure(results, args.out.with_name("log_loss_methods.png"))
    args.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
