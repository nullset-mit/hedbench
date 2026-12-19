# Post-training Qwen3.5-2B on the headline task: SFT + RL

The Qwen3.5-2B rows in [writer_accuracy.md](writer_accuracy.md) beyond the base model come from
training it to write this benchmark's headlines.

![Post-training Qwen3.5-2B on the headline task](writer_rl.png)

- **SFT (`Qwen3.5-2B + writer SFT`):** gpt-6.1-terra's headlines for MFHHD's 2,768 English train articles,
  written with this benchmark's own prompt and all within 14 words. LoRA, best validation
  checkpoint.
- **RL (`Qwen3.5-2B + writer SFT + RL`):** on-policy Dr. GRPO (no KL), 125 steps × 32
  articles × 8 headlines, rewarded by Jev's accuracy grade.
  - With the length penalty, the reward falls to nothing at 17 words.
  - The benchmark row is the SFT start with the penalty.

What the RL runs show (accuracy by Jev on the 1,000 test passages):

| Start | RL | Rated accurate | Accurate and at most 14 words | Words |
|---|---|---|---|---|
| base | none | 81.1% | 59.4% | 12.9 |
| terra SFT | none | 85.6% | 84.5% | 10.8 |
| base | no penalty | 95.7% | 26.7% | 17.4 |
| terra SFT | no penalty | 95.0% | 92.4% | 10.1 |
| base | penalty | 94.3% | 94.3% | 8.6 |
| terra SFT | penalty | 94.6% | 94.5% | 7.5 |

- **RL adds about 9 points over the SFT model and about 14 over base.**
- **Without the penalty, RL from base writes sentence-long headlines.** From the SFT start it
  stays short.
- **With the penalty, the two starts end in the same place** (+0.3 points, 95% interval
  [-1.4, +1.9]), above Qwen3.5-9B (92.8%).