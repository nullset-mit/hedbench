# Post-training Qwen3.5-2B as a judge: SFT + RL

The Qwen3.5-2B judge rows in [judge_alpha.md](judge_alpha.md) beyond the base model come from
training it to judge headline accuracy, with probabilities for each level.

- **Training data:** MFHHD's 2,507 English train pairs (article excerpt and headline), labelled
  with Jev's level; 279 more held out for choosing checkpoints. None are among the 1,000 gold
  test pairs.
- **SFT (`Qwen3.5-2B + judge SFT`):** a LoRA (rank 32) trained on the probabilities of the four
  level letters as the first token (the `option` method), with log loss against Jev's level.
  4 epochs, LR 5e-5, best validation checkpoint.
- **RL (`Qwen3.5-2B + judge SFT + RL`):** PRDO from the SFT model, no KL term. The model writes a
  rationale (temperature 1); the level probabilities read right after it are scored against
  Jev's level with the Brier score. 400 steps × 8 pairs × 4 rationales, LR 1e-5.

On this benchmark:

| Judge | Ordinal α (1,000 pairs) | Exact | Log-loss skill, best method (raw) |
|---|---|---|---|
| Qwen3.5-2B | 0.16 [0.10, 0.22] | 32% | 0.84 (sampled) |
| + judge SFT | 0.65 [0.61, 0.70] | 60% | **0.40** (sampled) |
| + judge SFT + RL | **0.74** [0.71, 0.78] | 67% | 0.47 (sampled) |

- **SFT does most of the work.** Though it only trains the level probabilities, the plain answer
  HedBench scores for α improves too, from 0.16 to 0.65.
- **RL adds about 0.09 α** (accuracy 60% → 67%), but its raw probabilities are a little worse:
  RL makes the model overconfident. After temperature scaling the two are level (option
  method: 0.38 for the SFT, 0.34 for the RL model, two-fold cross-validated).
- **Stated and P(True) probabilities stay at uniform** for all three, even after temperature
  scaling. Training helps the methods it reads most directly (option, sampled).

What else was tried, scored as log loss on the 1,000 gold pairs after a temperature and level
biases (two-fold cross-validated; uniform 1.39, Jev 0.62):

- **What to train.** Option probabilities with log loss (0.77) beat Brier (0.78), the
  pseudospherical score (0.79), the plain answer's token (0.84), P(True) (0.93) and the
  untrained model (1.12).
- **RL from the SFT** (RLVR, RLCR with Brier, log or curriculum rewards, PRDO; with and without
  KL): none improves log loss beyond noise (0.76-0.78). All raise α (0.68-0.74) and make raw
  probabilities worse. PRDO with Brier gave the best α, so it is the row here.
- **RL from the untrained model:** PRDO (0.79) far ahead of RLVR (0.94), but behind SFT.
- **Training aimed at another method** wins on that method only: ConfTuner on binned stated
  confidence, P(True) SFT on P(True). Neither comes near option SFT read as option probabilities.