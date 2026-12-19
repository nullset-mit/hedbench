# HedBench

How well can a language model judge whether a news headline is faithful to its article?
HedBench gives a judge 1,000 article–headline pairs from MFHHD (Shen et al.,
Findings of EMNLP 2024, [arXiv:2407.15975](https://arxiv.org/abs/2407.15975)),
asks how accurately each headline describes its article,
and scores its answers against gold labels.
It runs on [Inspect AI](https://inspect.aisi.org.uk/), so the judge can be any Inspect model:
an API model, a local model through Ollama or vLLM, or anything behind an OpenAI-compatible server.

## Evaluate a judge

```bash
pip install -e .
python data/download.py     # fetches MFHHD and checks its SHA-256 sums

inspect eval hedbench/headline_accuracy --model openai/gpt-6-luna -T limit=100
inspect view
```

The judge sees the article excerpt and the headline, and answers Reliability's
headline-accuracy question (Pratelli et al., WebSci 2025):
*how accurate is the headline with the content of the news?*
— inaccurate, fairly inaccurate, fairly accurate or accurate.
Omit `-T limit` to use all 1,000 English test pairs.

The scores:

- `exact`: the share of pairs where the judge gives the gold level;
- `within_one`: the share where it is at most one level away;
- `abs_error`: the mean number of levels it is off;
- `ordinal_alpha`: Krippendorff's ordinal α between the judge and the gold levels,
  agreement beyond chance with near misses counted as partly right;
- `unanswered`: the share of pairs with no readable answer.

An unreadable reply counts as wrong, and as three levels off; α leaves it out.
`-T per_level=25` runs a balanced subset of 25 pairs per gold level.
By default the judge gives one answer at temperature 0;
`-T method=...` asks through any [inspect-proba](https://pypi.org/project/inspect-proba/) method instead
(for example `verbalized`, to get a probability for each level).
Don't score Opus 5.5, Gemini 4 Carbon or gpt-6.2-sol this way:
the gold labels come from them.

## Results

![Judging, probabilities and writing, one row per model with 95% intervals](reports/summary.png)

Each row is a model; the three panels, each with 95% intervals:

1. **Judging**: Krippendorff's ordinal α between the model's single answer (temperature 0) and the
   gold levels on all 1,000 pairs. Details, costs and reasoning settings:
   [reports/judge_alpha.md](reports/judge_alpha.md). The Qwen3.5-2B judge SFT and judge SFT + RL
   rows were trained as judges ([reports/judge_training.md](reports/judge_training.md)).
2. **Probabilities**: log-loss skill of the model's probabilities for the gold level, scaled so Jev
   is 0 and uniform guessing 1 (lower is better), raw forecasts, on the balanced 100 pairs, with
   the model's best elicitation method named (choosing the best of several flatters it a little).
   Every method, and the same after cross-validated
   temperature scaling: [reports/log_loss.md](reports/log_loss.md).
3. **Writing**: the share of the model's 1,000 headlines that Jev grades accurate. Details and
   costs: [reports/writer_accuracy.md](reports/writer_accuracy.md). The Qwen3.5-2B rows at the
   bottom are writers only: Qwen3.5-2B + writer SFT and Qwen3.5-2B + writer SFT + RL were trained on the
   headline task ([reports/writer_training.md](reports/writer_training.md)).

How the way probabilities are asked for matters, for API and open models, without and with
temperature scaling (two-fold cross-validated; lower is better, Jev = 0, uniform = 1):

![Log-loss skill by elicitation method, API and open models, raw and temperature-scaled](reports/log_loss_methods.png)

For API models, asking for the probabilities directly (`verbalized`) does best; open models'
stated probabilities are badly overconfident until temperature-scaled, and without scaling only
`sampled` and `p_true` beat uniform guessing. Details: [reports/log_loss.md](reports/log_loss.md).

Open models (marked "open") ran on a rented A100 through vLLM; the rest through their APIs.
Opus 5.5, Gemini 4 Carbon and gpt-6.2-sol are left out of judging, since the gold levels come
from them. The figure and the judging and writing pages are built by `analysis/results.py`.

## Why headline accuracy, and not MFHHD's labels

MFHHD's annotators label each headline support, neutral or contradict.
Three strong judges (Opus 5.5, Gemini 4 Carbon and gpt-6.2-sol) agree with each other on that question
(Krippendorff's α = 0.73 on the 1,000 English test pairs),
but barely with the annotators (α = 0.03–0.09).
Where the judges disagree with the annotators most sharply, the annotators are wrong:
in all 36 pairs labelled *support* that every judge rated *inaccurate*,
a manual review found the headline unsupported by the article.
Plausible explanations include the release of only excerpts from the articles,
along with the ambiguity of whether a headline that ignores the article text is *contradicting* it.
For that reason, we preferred the Reliability question where the same judges agree well (ordinal α = 0.83),
and all but 12 pairs are within one level.  We use human labels for those 12 pairs, and then
judge's majority vote for the other 988 labels (`hedbench/rubric/headline_accuracy_gold.json`).
The full argument, with figures, is in `reports/switch_to_headline_accuracy.html`.

## Other tasks

- `hedbench/rubric_questions`:
  asks questions from four papers' rubrics and our own (`hedbench/rubric/questions_all.yaml`) about each pair,
  unscored.  Options:
  `groups` (e.g. `reliability`, `mfhhd`; default all),
  `limit`,
  `balanced` (the same number of pairs from each MFHHD class),
  `exclude_balanced`,
  `split`,
  `language`,
  `method`,
  `confidence_bins` (with `method=stated_confidence`: the confidence must be one of that many
  bin midpoints, e.g. 10 gives 0.05, 0.15, ..., 0.95; also on `hedbench/headline_accuracy`).
- `hedbench/judge_agreement`:
   MFHHD's own question, scored against its annotators;
   `-T elicit=...` asks it through an inspect-proba method to get probabilities (Jev as `typesafe/jev-latest` with `elicit=native`).
- `hedbench/write_headlines`:
   the model under test writes a headline from the article opening; a grader (`--model-role grader=...`) judges it.

`analysis/headline_accuracy_gold.py` builds the gold labels from the judges' logs and the manual votes;
`analysis/switch_report.py` builds the report.
`pip install -e ".[dev]"` adds the tools;
`pytest tests` runs without API calls.

MFHHD is not redistributed here;
its authors publish it at https://bit.ly/MFHHD-dataset and remain its licensors.
Rubric wording is quoted from the cited papers for evaluation and attribution.
