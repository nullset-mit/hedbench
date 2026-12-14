# Log-loss skill of judges' probability forecasts

How good each judge's probabilities for the headline-accuracy gold level are, by elicitation method,
on the balanced 100 test pairs (25 per gold level). Each cell is a **skill score on log loss,
rescaled so that Jev scores 0 and uniform guessing (25% on each level) scores 1**:

    (judge's log loss − Jev's log loss) / (log 4 − Jev's log loss)

Lower is better: below 0 beats Jev, above 1 is worse than knowing nothing. Jev's log loss is
0.736 raw and 0.737 after
temperature scaling; log 4 = 1.386. Intervals are 95% paired bootstraps over pairs
(judge and Jev resampled together). A judge's unanswered pairs (n < 100) are left out, and Jev is
scored on the same pairs.

## Raw forecasts

| Judge | Where | sampled | verbalized | stated | option | p_true |
|---|---|---|---|---|---|---|
| Jev | API |  |  | 0.00 [0.00, 0.00] |  |  |
| Claude Haiku 5.5 | API | 0.20 [-0.09, 0.49] | 0.11 [-0.09, 0.25] | 0.20 [0.00, 0.41] |  |  |
| DeepSeek V4.1 Flash | API | 0.27 [0.06, 0.52] | 0.09 [-0.09, 0.28] | 0.95 [0.49, 1.60] |  |  |
| gpt-6-luna | API | 0.41 [0.18, 0.72] | 0.36 [0.16, 0.62] | 1.37 [0.78, 2.17] |  |  |
| GLM 5.3 Flash | API | 0.30 [0.11, 0.55] | 0.41 [0.12, 0.78] (n=98) | 0.85 [0.45, 1.43] (n=89) |  |  |
| Qwen3.8-27B | open, Vast | 0.65 [0.39, 0.97] | 1.73 [1.03, 2.79] | 2.23 [1.40, 3.31] | 0.80 [0.49, 1.28] | 0.55 [0.41, 0.66] |
| Ministral 3 14B | open, Vast | 0.60 [0.33, 0.85] | 1.97 [1.13, 2.83] | 2.03 [1.34, 2.87] | 1.17 [0.80, 1.60] | 0.66 [0.55, 0.79] |
| Qwen3.5-9B | open, Vast | 0.77 [0.54, 1.12] | 5.12 [3.47, 7.43] (n=89) | 3.78 [2.63, 5.29] (n=94) | 1.20 [0.81, 1.73] | 0.85 [0.75, 0.97] |
| Gemma 4 E2B | open, Vast | 0.89 [0.56, 1.27] | 4.67 [3.69, 5.92] (n=97) | 3.11 [2.00, 4.56] | 3.42 [2.44, 4.94] | 1.44 [1.10, 1.84] |
| Qwen3-1.7B | open, Vast | 1.32 [0.92, 1.79] | 4.26 [3.21, 5.62] (n=98) | 4.94 [3.98, 6.26] | 3.32 [2.48, 4.60] | 1.09 [0.99, 1.21] |
| *Uniform guessing* | – | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Temperature-scaled forecasts (two-fold cross-validation)

Each judge's log-probabilities are divided by one temperature, fitted to minimise log loss.
To avoid fitting and scoring on the same pairs, the 100 pairs are split in half (alternating within
each gold level, so each half has 50 pairs, 12–13 per level). A temperature fitted on the first half
scores the second half, and one fitted on the second half scores the first. The two directions' losses
are then pooled, so every one of the 100 pairs is scored exactly once, always by a temperature fitted
without it. Jev is temperature-scaled the same way, so 0 is again Jev after scaling. A temperature
above 1 means the judge was overconfident.

| Judge | Where | sampled | verbalized | stated | option | p_true |
|---|---|---|---|---|---|---|
| Jev | API |  |  | 0.00 [0.00, 0.00] |  |  |
| Claude Haiku 5.5 | API | 0.17 [-0.07, 0.43] | 0.03 [-0.21, 0.24] | 0.22 [-0.02, 0.46] |  |  |
| DeepSeek V4.1 Flash | API | 0.25 [0.07, 0.45] | 0.09 [-0.07, 0.26] | 0.43 [0.25, 0.63] |  |  |
| gpt-6-luna | API | 0.34 [0.17, 0.53] | 0.27 [0.12, 0.43] | 0.44 [0.26, 0.64] |  |  |
| GLM 5.3 Flash | API | 0.28 [0.12, 0.47] | 0.32 [0.14, 0.51] (n=98) | 0.46 [0.30, 0.66] (n=89) |  |  |
| Qwen3.8-27B | open, Vast | 0.52 [0.38, 0.71] | 0.58 [0.45, 0.76] | 0.71 [0.57, 0.90] | 0.50 [0.38, 0.67] | 0.55 [0.41, 0.69] |
| Ministral 3 14B | open, Vast | 0.55 [0.35, 0.76] | 0.61 [0.35, 0.86] | 0.72 [0.55, 0.91] | 0.73 [0.58, 0.89] | 0.66 [0.52, 0.82] |
| Qwen3.5-9B | open, Vast | 0.63 [0.51, 0.79] | 0.94 [0.84, 1.08] (n=89) | 0.89 [0.78, 1.04] (n=94) | 0.79 [0.65, 0.95] | 0.85 [0.73, 0.99] |
| Gemma 4 E2B | open, Vast | 0.66 [0.51, 0.85] | 1.01 [0.92, 1.09] (n=97) | 0.79 [0.66, 0.93] | 0.92 [0.81, 1.05] | 1.00 [1.00, 1.01] |
| Qwen3-1.7B | open, Vast | 0.84 [0.70, 0.98] | 0.90 [0.76, 1.04] (n=98) | 1.01 [0.99, 1.03] | 1.00 [0.96, 1.04] | 1.00 [1.00, 1.00] |
| *Uniform guessing* | – | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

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
- Each probability is floored at 0.001 before taking logs. Open models ran on a rented A100
  through vLLM 0.35 with thinking off; API judges ran with reasoning off where allowed (GLM 5.3
  Flash at low).

<details><summary>Fitted temperatures (fold 1 → scores fold 2, fold 2 → scores fold 1)</summary>

| Judge | Method | Fitted on fold 1 | Fitted on fold 2 |
|---|---|---|---|
| Jev | stated | 1.03 | 0.97 |
| Claude Haiku 5.5 | sampled | 1.15 | 1.34 |
| Claude Haiku 5.5 | verbalized | 0.56 | 0.62 |
| Claude Haiku 5.5 | stated | 0.82 | 1.05 |
| DeepSeek V4.1 Flash | sampled | 1.26 | 1.16 |
| DeepSeek V4.1 Flash | verbalized | 1.05 | 1.32 |
| DeepSeek V4.1 Flash | stated | 2.16 | 2.36 |
| gpt-6-luna | sampled | 1.39 | 1.39 |
| gpt-6-luna | verbalized | 1.40 | 1.75 |
| gpt-6-luna | stated | 2.68 | 2.80 |
| GLM 5.3 Flash | sampled | 1.28 | 1.20 |
| GLM 5.3 Flash | verbalized | 1.74 | 1.55 |
| GLM 5.3 Flash | stated | 2.15 | 1.99 |
| Qwen3.8-27B | sampled | 1.69 | 1.51 |
| Qwen3.8-27B | verbalized | 3.48 | 3.67 |
| Qwen3.8-27B | stated | 3.77 | 3.79 |
| Qwen3.8-27B | option | 2.16 | 2.09 |
| Qwen3.8-27B | p_true | 0.94 | 0.80 |
| Ministral 3 14B | sampled | 1.34 | 1.45 |
| Ministral 3 14B | verbalized | 3.14 | 4.69 |
| Ministral 3 14B | stated | 4.07 | 3.48 |
| Ministral 3 14B | option | 2.85 | 2.84 |
| Ministral 3 14B | p_true | 0.87 | 0.81 |
| Qwen3.5-9B | sampled | 1.70 | 1.70 |
| Qwen3.5-9B | verbalized | 7.32 | 14.75 |
| Qwen3.5-9B | stated | 6.09 | 8.59 |
| Qwen3.5-9B | option | 2.24 | 3.30 |
| Qwen3.5-9B | p_true | 0.91 | 0.88 |
| Gemma 4 E2B | sampled | 1.74 | 2.15 |
| Gemma 4 E2B | verbalized | 8.11 | 43.83 |
| Gemma 4 E2B | stated | 5.29 | 5.69 |
| Gemma 4 E2B | option | 5.62 | 11.03 |
| Gemma 4 E2B | p_true | 50.00 | 50.00 |
| Qwen3-1.7B | sampled | 2.44 | 3.28 |
| Qwen3-1.7B | verbalized | 6.34 | 10.40 |
| Qwen3-1.7B | stated | 50.00 | 50.00 |
| Qwen3-1.7B | option | 14.79 | 50.00 |
| Qwen3-1.7B | p_true | 50.00 | 24.96 |

</details>

Built by `analysis/log_loss_table.py`.
