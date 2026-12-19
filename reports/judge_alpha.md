# Judging: single answers against the gold levels

Each judge rates how accurately each of the 1,000 English MFHHD test headlines describes its
article excerpt (Reliability's headline-accuracy question: inaccurate, fairly inaccurate, fairly
accurate, accurate), giving one answer at temperature 0. Scored against HedBench's gold levels
(`hedbench/rubric/headline_accuracy_gold.json`) with Krippendorff's ordinal alpha (95% bootstrap
interval over pairs), the share of exact matches and of answers within one level. Unanswered
pairs count as wrong in exact and within-one, and are left out of alpha.

| Judge | Reasoning | α vs gold [95% CI] | Exact | Within one level | Unanswered | Cost |
|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | off | **0.88** [0.86, 0.90] | 82% | 100% | 0.0% | $2.99 |
| Gemini 4 Hydrogen | low | **0.86** [0.83, 0.88] | 78% | 99% | 0.0% | $2.50 |
| gpt-6.1-terra | off | **0.84** [0.81, 0.87] | 80% | 100% | 0.0% | $0.55 |
| Jev, rounded average level | n/a | **0.83** [0.80, 0.86] | 78% | 99% | 0.0% | ~$0.01 |
| Claude Haiku 5.5 | off | **0.82** [0.79, 0.85] | 74% | 99% | 0.0% | $0.15 |
| gpt-6-luna | off | **0.80** [0.76, 0.83] | 72% | 98% | 0.0% | $0.06 |
| GLM 5.4 | low | **0.79** [0.76, 0.83] | 76% | 99% | 0.0% | $0.85 |
| DeepSeek V4.1 Flash | off | **0.78** [0.75, 0.81] | 68% | 95% | 0.0% | $0.08 |
| GLM 5.3 Flash | low | **0.76** [0.72, 0.79] | 68% | 94% | 5.1% | $0.09 |
| Jev, most likely level | n/a | **0.75** [0.71, 0.78] | 72% | 98% | 0.0% | ~$0.01 |
| Qwen3.5-2B + judge SFT + RL (open) | off | **0.74** [0.71, 0.78] | 67% | 94% | 2.5% | – |
| Qwen3.5-2B + judge SFT (open) | off | **0.65** [0.61, 0.70] | 60% | 90% | 1.1% | – |
| Qwen3.8-27B (open) | off | **0.62** [0.57, 0.67] | 62% | 92% | 0.0% | ~$0.12 |
| Gemma 4 E2B (open) | off | **0.62** [0.57, 0.66] | 61% | 93% | 0.0% | ~$0.05 |
| Ministral 3 14B (open) | n/a | **0.51** [0.45, 0.56] | 44% | 79% | 0.0% | ~$0.11 |
| Qwen3.5-9B (open) | off | **0.45** [0.38, 0.51] | 58% | 86% | 4.0% | ~$0.09 |
| Qwen3-1.7B (open) | off | **0.44** [0.38, 0.49] | 43% | 87% | 0.5% | ~$0.03 |
| Qwen3.5-2B (open) | off | **0.16** [0.10, 0.22] | 32% | 65% | 0.3% | – |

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
