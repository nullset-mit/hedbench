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

Cheaper judges on all 1,000 pairs, one answer each at temperature 0,
with reasoning off where the model allows it:

| Judge | Reasoning | α vs gold [95% CI] | Exact | Within one level | Unanswered | Cost |
|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | off | **0.88** [0.86, 0.90] | 82% | 100% | 0 | $2.99 |
| Gemini 4 Hydrogen | low | **0.86** [0.83, 0.88] | 78% | 99% | 0 | $2.50 |
| gpt-6.1-terra | off | **0.84** [0.81, 0.87] | 80% | 100% | 0 | $0.55 |
| Jev, rounded average level | n/a | **0.83** [0.80, 0.86] | 78% | 99% | 0 | ~$0.01 |
| Claude Haiku 5.5 | off | **0.82** [0.79, 0.84] | 74% | 99% | 0 | $0.15 |
| gpt-6-luna | off | **0.80** [0.76, 0.83] | 72% | 98% | 0 | $0.06 |
| GLM 5.4 | low | **0.79** [0.76, 0.82] | 76% | 99% | 0 | $0.85 |
| DeepSeek V4.1 Flash | off | **0.78** [0.75, 0.81] | 68% | 95% | 0 | $0.08 |
| GLM 5.3 Flash | low | **0.76** [0.72, 0.80] | 68% | 94% | 5.1% | $0.09 |
| Jev, most likely level | n/a | **0.75** [0.71, 0.79] | 72% | 98% | 0 | ~$0.01 |
| Qwen3.8-27B (open) | off | **0.62** [0.57, 0.67] | 62% | 92% | 0 | ~$0.12 |
| Gemma 4 E2B (open) | off | **0.62** [0.57, 0.66] | 61% | 93% | 0 | ~$0.05 |
| Ministral 3 14B (open) | n/a | **0.51** [0.45, 0.55] | 44% | 79% | 0 | ~$0.11 |
| Qwen3.5-9B (open) | off | **0.45** [0.39, 0.51] | 58% | 86% | 4.0% | ~$0.09 |
| Qwen3-1.7B (open) | off | **0.44** [0.38, 0.49] | 43% | 87% | 0.5% | ~$0.03 |

Intervals are bootstrap resamples of the pairs.
Hydrogen, GLM 5.4 and GLM 5.3 Flash cannot switch reasoning off, so they ran at their lowest setting;
GLM 5.3 Flash returned empty replies on 5% of pairs.
Jev (`typesafe/jev-latest`, `-T method=native`) gives a probability for each level rather than one answer:
its most likely level is what the task scores, and rounding its probability-weighted average level
to the nearest level agrees much better with the gold (the two differ on 139 pairs).
Jev's cost is estimated: TypeSafe charges $0.042 per million input tokens with output free, and its runs report no token counts, so we counted about 250,000 input tokens from the text sent.
Costs are from each run's token counts at list prices (GLM and DeepSeek through Mistral, estimated).
The open models ran on a rented A100 80 GB (Vast.ai, about $1 an hour) through vLLM 0.35 with thinking off,
and their single answer is the first turn of the `stated_confidence` method (one plain answer at temperature 0);
their cost is the GPU time to download, load and answer, at the box's hourly rate.
For scale, the three gold judges agree with each other at ordinal α = 0.83,
and always answering "accurate" gets 49% exact.

How good the judges' *probabilities* are, by elicitation method (verbalized, sampled, stated confidence,
and for open models the token-probability methods option and p_true), is in
[reports/log_loss.md](reports/log_loss.md): log-loss skill scaled so Jev is 0 and uniform guessing 1,
raw and after cross-validated temperature scaling.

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
  `method`.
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
