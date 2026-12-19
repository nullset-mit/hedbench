# Writing: headline accuracy as graded by Jev

Each writer reads the excerpt of each of the 1,000 English MFHHD test articles and writes "one
neutral, informative headline of at most 14 words" (`hedbench/write_headlines`, temperature 0,
reasoning off where allowed). Jev grades each headline with the headline-accuracy question;
a headline counts as accurate when Jev's probability-weighted average level rounds to "accurate".
The mean level averages that probability-weighted level without rounding.
Intervals are Wilson 95% intervals.

| Writer | Rated accurate [95% CI] | Mean level (0–3) | Words | Over 14 words | Cost |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 | **97.3%** [96.1%, 98.1%] | 2.89 | 13.1 | 15% | $0.90 |
| Gemini 4 Hydrogen | **97.3%** [96.1%, 98.1%] | 2.90 | 11.5 | 0% | $3.66 |
| gpt-6.1-terra | **97.2%** [96.0%, 98.1%] | 2.90 | 10.6 | 0% | $0.26 |
| gpt-6-luna | **96.3%** [94.9%, 97.3%] | 2.89 | 12.1 | 8% | $0.03 |
| DeepSeek V4.1 Flash | **95.4%** [93.9%, 96.5%] | 2.88 | 10.7 | 1% | $0.03 |
| Claude Haiku 5.5 | **94.8%** [93.2%, 96.0%] | 2.86 | 11.9 | 4% | $0.04 |
| Qwen3.5-2B + writer SFT + RL (open) | **94.6%** [93.0%, 95.8%] | 2.87 | 7.5 | 0% | ~$0.07 |
| GLM 5.4 | **94.5%** [92.9%, 95.8%] | 2.86 | 11.7 | 3% | $0.32 |
| Qwen3.8-27B (open) | **94.0%** [92.4%, 95.3%] | 2.85 | 10.6 | 0% | ~$0.05 |
| GLM 5.3 Flash | **93.8%** [92.1%, 95.1%] | 2.86 | 12.4 | 10% | $0.04 |
| Qwen3.5-9B (open) | **92.8%** [91.0%, 94.2%] | 2.84 | 10.7 | 0% | ~$0.03 |
| Gemma 4 E2B (open) | **92.2%** [90.4%, 93.7%] | 2.83 | 9.9 | 0% | ~$0.04 |
| Ministral 3 14B (open) | **87.5%** [85.3%, 89.4%] | 2.76 | 10.4 | 0% | ~$0.05 |
| Qwen3.5-2B + writer SFT (open) | **85.6%** [83.3%, 87.6%] | 2.74 | 10.8 | 1% | ~$0.07 |
| Qwen3-1.7B (open) | **82.1%** [79.6%, 84.4%] | 2.69 | 10.6 | 5% | ~$0.01 |
| Qwen3.5-2B (open) | **81.1%** [78.6%, 83.4%] | 2.67 | 12.9 | 26% | ~$0.07 |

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
