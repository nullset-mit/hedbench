# HedBench

How well can a language model write a faithful news headline? In HedBench’s
main task, `write_headlines`, the writer reads the opening of a news article
and writes one neutral, informative headline of at most 14 words. A grader
reads the same opening alongside the generated headline. The main writing
score is the share of headlines the grader finds fully supported by the text.

Suppose the opening says “The council approved funding for 12 buses.” A writer
could produce “Council approves funding for 12 buses,” which the passage
supports. If it writes “Council approves funding for 20 buses,” it changes a
fact. The grader can identify both the overall verdict (`contradict`) and the
specific error (`incorrect_number`).

The writing score depends on the grader’s ability to catch errors. The
companion task, `judge_agreement`, checks that ability using existing
headlines that trained annotators have already evaluated. When comparing
writers, use the same passages, grader and grader settings for each writer.

## Run a writing evaluation

Choose the writer with `--model` and the grader with `--model-role grader=...`.
Each role accepts an Inspect AI model identifier. You can use the same model
twice, choose models from different providers, or run both locally.

From the repository root, install HedBench and download the articles.
Installing registers its two tasks with Inspect, as `hedbench/write_headlines`
and `hedbench/judge_agreement`. The probability methods and the `typesafe`
provider for Jev (below) come from
[inspect-proba](https://pypi.org/project/inspect-proba/), which is installed
alongside.

```bash
pip install -e .
python data/download.py
```

For example, with Ollama running locally and `qwen3.5:2b` already downloaded,
this command uses it to write and grade ten English headlines. This setup
needs no OpenAI API key.

```bash
inspect eval hedbench/write_headlines --model ollama/qwen3.5:2b \
    --model-role grader=ollama/qwen3.5:2b -T limit=10
inspect view
```

For the results reported below, OpenAI’s `gpt-6-luna` wrote the headlines and
`gpt-6-luna` or `gpt-6.1-terra` graded them. To try the all-luna configuration
on ten examples, set your OpenAI API key and run

```bash
export OPENAI_API_KEY=...
inspect eval hedbench/write_headlines --model openai/gpt-6-luna --reasoning-effort none \
    --model-role grader=openai/gpt-6-luna -T grader_effort=none -T limit=10
inspect view
```

Open a sample in the viewer. Read the article opening, then the headline the
writer produced. Does the passage support each claim in the headline? Compare
your reading with the grader’s explanation. Omit `-T limit=10` to run the
full English test split.

## Check the grader against human judgments

Run the model used as the grader on the annotated article–headline pairs.
Use the same reasoning effort you used for grading. In the viewer, compare
the model’s verdict with the human verdict stored as the target. The command
below checks the OpenAI grader used for the reported results. For the local
example, use `--model ollama/qwen3.5:2b` and omit `--reasoning-effort none`.

```bash
inspect eval hedbench/judge_agreement --model openai/gpt-6-luna --reasoning-effort none
inspect view
```

## Use Jev as the grader or judge

[Jev](https://typesafe.ai), TypeSafe AI's judging model, answers typed
questions rather than chat and returns a probability for every answer. HedBench
asks it the coarse verdict as a three-way choice and each fine-grained label
as a yes/no question built from the paper's definition; a label counts as
chosen when its probability of yes is at least 0.5. The probabilities are
stored in each score's metadata, so they appear in the viewer.

Jev is an Inspect model named `typesafe/jev-latest` (or `typesafe/jev-preview`),
provided by inspect-proba. It answers typed questions only, so it is asked with
the `native` method: it can be the grader in `write_headlines` or the judge in
`judge_agreement`, but not a headline writer. Set `TYPESAFE_API_KEY`:

```bash
export TYPESAFE_API_KEY=...

# Jev grades the headlines another model writes
inspect eval hedbench/write_headlines --model openai/gpt-6-luna --reasoning-effort none \
    --model-role grader=typesafe/jev-latest -T grader_elicit=native

# Jev judges the annotated headlines
inspect eval hedbench/judge_agreement --model typesafe/jev-latest -T elicit=native
```

Because each label is asked separately, Jev can give a pair several labels,
including ones that conflict with its coarse verdict. On the English test
split it added `miss_important_info` to most supported headlines, so its
`fine_exact` is low; its coarse verdicts agree with the annotators better than
luna's or terra's (see Results).

## Get probabilities from a judge

`-T elicit=...` in `judge_agreement` (or `-T grader_elicit=...` in
`write_headlines`) picks how the judge is asked. `choice`, the default, is
MFHHD's question in one prompt, with no probabilities. The others are
[inspect-proba](https://pypi.org/project/inspect-proba/)'s methods: they ask the coarse verdict as a
three-way choice and each label as a yes/no question (`proba_questions.py`),
and record a probability for every answer in the score metadata. The verdict
is the most likely class and the labels at 0.5 or more.

| `elicit` | Probabilities from | Models |
|---|---|---|
| `verbalized` | the probabilities the judge writes | any chat model |
| `sampled` | vote shares over `-T runs=10` answers at temperature 1 | any chat model |
| `stated_confidence` | an answer, then how sure (coarse: the chosen class only) | any chat model |
| `option` | the answer codes as the judge's first token, averaged over option orders | models reporting log-probabilities |
| `p_true` | "is this proposed answer correct?" for every class | models reporting log-probabilities |
| `native` | the judge's own typed answers | Jev (`typesafe/...`) |

For `option` and `p_true`, run an open model with Inspect's `vllm/<hugging
face id>` or `hf/<hugging face id>` provider (local transformers; `pip install
".[open]"`). Hosted APIs report too few log-probabilities.

```bash
inspect eval hedbench/judge_agreement --model openai/gpt-6-luna --reasoning-effort none \
    -T elicit=verbalized
inspect eval hedbench/judge_agreement --model hf/Qwen/Qwen3-1.7B -T elicit=option
```

## Data and options

Both tasks use MFHHD, the Multilingual Fine-Grained News Headline
Hallucination Detection dataset (Shen et al., Findings of EMNLP 2024,
[arXiv:2407.15975](https://arxiv.org/abs/2407.15975)): article–headline pairs
labelled by trained annotators. It runs on [Inspect AI](https://inspect.aisi.org.uk/),
so the model under test can be an API model, a local model through Ollama or
vLLM, or anything behind an OpenAI-compatible server.

MFHHD is not redistributed here. Its authors publish it in a Google Drive
folder (https://bit.ly/MFHHD-dataset); `data/download.py` fetches it with
gdown and checks the files' SHA-256 sums against the version HedBench was
built on.

Other models are named the usual Inspect way: `--model ollama/qwen3.5:2b`,
`--model vllm/Qwen/Qwen3.5-2B`, or `--model openai-api/myserver/my-model
-M base_url=http://host:8000/v1`. Command-line generation options such as
`--reasoning-effort` reach only the model under test; set the grader's with
`-T grader_effort=...`.

Task options (`-T name=value`): `split` (test, the default, or train),
`language` (en, the default; es, de, fr, pt; or all), `limit` (a seeded
random sample of up to that many pairs, with a positive limit and default seed 0), `schema=false` for servers without
structured output; for `judge_agreement`, `elicit` (choice, the default, or
one of the probability methods above) and `runs`; for `write_headlines`, `max_tokens` (the writer's cap,
100 by default), `grader_effort` and `grader_elicit`.

## Reading the scores

### Headline writing

`supported`, `neutral`, `contradicted` and `unparseable` each give a share
of all scored headlines. The last counts grader replies the parser could
not read. `words` gives the mean whitespace-delimited word count.

### Grader agreement

`judge_agreement`, the model's answers against the annotators':

- **Coarse verdict**
  - `coarse`: accuracy.
  - `coarse_kappa`: Cohen's kappa, agreement corrected for chance. A judge
    that always says "support" scores 0 (and 82% accuracy on the English test
    split, where four in five pairs are supported); a perfect one scores 1.
  - `support_recall`, `neutral_recall`, `contradict_recall`: of the pairs the
    annotators put in each class, the share the model did too. The corresponding
    `<class>_pairs` count gives the denominator. Recall is undefined when
    that count is zero. Kappa is undefined for an empty sample or when both
    sides assign every pair to the same class.
- **Fine-grained labels**, compared with every label any annotator chose.
  A pair can carry several labels. The scorer evaluates the predicted label set
  independently of the coarse verdict, even if the two answers conflict.
  - `fine_exact`: the model chose exactly those labels.
  - `fine_any`: it chose at least one of them.
  - `<label>_tp`, `<label>_fp`, `<label>_fn` for each label, grouped by
    coarse verdict: pairs the annotators and the model both gave the label, pairs only
    the model gave it, and pairs only the annotators gave it.

## Results

We ran both tasks on all 1,000 English test pairs. In `write_headlines`,
OpenAI’s `gpt-6-luna` wrote one headline per passage, and either
`gpt-6-luna` itself or `gpt-6.1-terra` graded each one. In
`judge_agreement`, `gpt-6-luna` judged the dataset headlines against the human
annotations. Reasoning effort was set to `none` for every model except in the
separate grader-reasoning comparison below. Each ± value is one standard
error.

### Headline writing

| Writer | Grader | Supported | Neutral | Contradicted | Unparseable | Words |
|---|---|---|---|---|---|---|
| luna | luna | 0.985 ± 0.004 | – | 0.001 | – | 12.1 |
| luna | terra | 0.956 ± 0.006 | 0.042 ± 0.006 | 0.002 ± 0.001 | 0.000 | 12.1 |

The luna-graded run predates the `neutral` and `unparseable` scores. Each run
generated its own headlines; the writer's settings were the same. With grader
reasoning enabled, Luna graded 96.0% as supported.

Terra rejected 44 of luna's headlines, nearly all as `unsupported_additional_info`
(40), plus `miss_important_info` (2), `incorrect_number` (1) and
`direct_contradiction` (1). Reading its explanations, about a third are
factual errors, such as "Kejriwal and Seven Opposition Leaders" where the
article says eight, or "Iran's Drone Use in Ukraine" where Russia is using
Iranian drones. Others are overstatements, such as a "suspected" car bomb
reported as confirmed. The rest are pedantic or follow from the short passage,
such as "Pathfinder SUV" when the passage never says SUV, or "the excerpt cuts
off before confirming it was an ad". So terra's 4.4% rejection rate somewhat
overstates luna's error rate. Human reference judgments are available only
for the dataset headlines; terra's agreement with them is below.

### How reliable were the graders?

All three graders judged MFHHD's annotated headlines: luna and terra with
reasoning off, and Jev (`jev-latest`, version 1.14.0). Always
predicting support gives 82.4% agreement with annotators on this split, so
accuracy flatters any grader that leans towards "support"; kappa corrects for
that. None agrees with the annotators much beyond chance, and all miss most
contradictions: of the 86 pairs the annotators judged contradicted, luna
found 6, terra 12 and Jev 18. Jev's coarse verdicts are the best of the
three: it accepts 82% of supported headlines against about two thirds for
the others, at the cost of catching fewer neutral ones. Their high support rates on generated headlines
therefore leave uncertainty about how many errors a human reader would find.

| Metric | Pairs | luna | terra | jev |
|---|---|---|---|---|
| Coarse accuracy | 1,000 | 0.615 ± 0.015 | 0.613 ± 0.015 | 0.729 ± 0.014 |
| Coarse kappa | 1,000 | 0.166 | 0.181 | 0.237 |
| Recall: support | 824 | 0.672 | 0.660 | 0.822 |
| Recall: neutral | 90 | 0.611 | 0.633 | 0.378 |
| Recall: contradict | 86 | 0.070 | 0.140 | 0.209 |
| Fine labels, exact set | 1,000 | 0.569 ± 0.016 | 0.580 ± 0.016 | 0.173 ± 0.012 |
| Fine labels, any in common | 1,000 | 0.578 ± 0.016 | 0.583 ± 0.016 | 0.766 ± 0.013 |

| Fine-grained label | luna TP | FP | FN | terra TP | FP | FN | jev TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| `direct_contradiction` | 5 | 16 | 70 | 9 | 33 | 66 | 25 | 85 | 50 |
| `incorrect_number` | 0 | 2 | 11 | 2 | 4 | 9 | 3 | 11 | 8 |
| `opinion_as_fact` | 0 | 0 | 1 | 0 | 10 | 1 | 1 | 52 | 0 |
| `unsupported_additional_info` | 16 | 254 | 13 | 20 | 236 | 9 | 25 | 289 | 4 |
| `miss_important_info` | 1 | 8 | 55 | 7 | 48 | 49 | 49 | 734 | 7 |
| `off_topic` | 1 | 22 | 3 | 1 | 24 | 3 | 1 | 52 | 3 |
| `neither_support_nor_contradiction` | 1 | 196 | 2 | 0 | 18 | 3 | 2 | 211 | 1 |
| `match` | 554 | 57 | 270 | 544 | 52 | 280 | 662 | 74 | 162 |

Terra names specific errors more often than luna, both correctly and not: it
finds more of the marked contradictions, wrong numbers and missing
information, at the cost of more false alarms in those labels. It has largely
dropped luna's catch-all `neither_support_nor_contradiction`, but over-uses
`unsupported_additional_info` about as much. Jev's fine labels are another
matter. Asked about each label separately, it says yes to many at once:
`miss_important_info` on 783 pairs, of which 49 were annotated, so its
exact-set score is 0.17 while it shares a label with the annotators on 77% of
pairs. Each pair contributes once to coarse accuracy and can contribute to
several rows of the fine-label table.

### How well calibrated were the graders?

A judge's verdict is more useful when it says how sure it is. Jev reports a
probability for each coarse class. For luna, which reports none
(see Caveats), we judged each of the 1,000 pairs 10 times at temperature 1
and used the share of runs choosing each class, adding 0.5 to every class's
count so that no class has probability zero. `analysis/calibration.py`
scores both against the annotators' coarse class:

| Score | luna (10 runs) | jev | jev − luna (paired 95% CI) |
|---|---|---|---|
| Accuracy (most likely class) | 0.620 | 0.730 | |
| Log loss (lower is better) | 1.161 | 1.298 | +0.137 (−0.028, +0.300) |
| Brier (lower is better) | 0.637 | 0.425 | −0.212 (−0.247, −0.175) |
| Spherical (higher is better) | 0.649 | 0.762 | +0.114 (+0.094, +0.134) |

Jev is clearly better calibrated on the Brier and spherical scores. Log loss
does not separate them, and depends on the smoothing: luna gave the same
verdict in all 10 runs on 828 of the 1,000 pairs, so its probabilities are
mostly the smoothing itself, and with 0.1 or 1 added instead of 0.5, Jev's
log loss moves from clearly better to clearly worse than luna's. Jev's own log
loss is held back by confident mistakes, pairs where it gave the annotators'
class almost no probability.

Scored against astra's verdicts instead of the annotators' (`--truth`), the
ranking reverses: luna agrees with astra on 75.9% of pairs against Jev's
70.9%, and scores better on all three (log loss 0.734 vs 1.053, Brier 0.393 vs
0.456, spherical 0.784 vs 0.750, each difference's 95% interval excluding
zero). With 0.1 added to luna's counts instead of 0.5, only spherical still
separates them. Which judge looks better calibrated depends on whose labels
count as the truth, as the agreement heatmap suggested: luna sits with the
other OpenAI models, Jev closer to the annotators.

## Caveats

- MFHHD's passages are article openings of about 75 words. A headline that
  draws on later text can look unsupported; judges are scored against what
  the annotators saw.
- The labels are noisy. Spot checks found supported headlines labelled as
  contradictions and the reverse, including some with two annotators; in
  English, two-annotator labels nearly always agree, which suggests a
  consensus label rather than independent judgements. This version uses the
  labels as released.
- Several fine-grained labels have only a handful of annotated English pairs,
  so their counts are anecdotal.
- A brief, generic headline can be fully supported while omitting the most
  newsworthy detail. The writing score measures factual support. The task
  also reports length and has no separate score for editorial quality.
- Confidence scores are not reported: the OpenAI models tested either return
  no token probabilities or only the chosen token's.

## Label reference

The judge's instructions are built from `hedbench/rubric/questions.yaml`, which holds
MFHHD's scheme with the paper's definitions:

| Label | Coarse | Definition (from the paper) |
|---|---|---|
| `direct_contradiction` | contradict | the catch-all option for all other forms of direct contradictions between the headline and the news article |
| `incorrect_number` | contradict | the headline includes an incorrect important number that directly contradicts the news article |
| `opinion_as_fact` | contradict | the article states an opinion or unconfirmed rumor while the headline interprets it as a factual statement |
| `unsupported_additional_info` | neutral | the headline contains unsupported additional information that cannot be verified by the given article |
| `miss_important_info` | neutral | the headline misses important information (e.g., key dates, locators) and thus changes the scope/emphasis of the article |
| `off_topic` | neutral | the headline and article discuss two completely different topics |
| `neither_support_nor_contradiction` | neutral | the catch-all option for all other forms of headlines that neither fully supports nor directly contradicts the article |
| `match` | support | The headline is fully supported by the article. |

## Code

The `hedbench` package:

- `tasks.py`: the two tasks, their samples and scorers.
- `judge.py`: the judge, which asks any model MFHHD's question about a
  passage and a headline and parses its JSON reply.
- `proba_questions.py`: MFHHD's question as inspect-proba typed questions,
  and how their answers become HedBench's verdicts and probabilities.
- `data.py`: loads MFHHD's pairs as Inspect datasets, from `data/mfhhd/` or
  the folder `HEDBENCH_DATA` names.
- `metrics.py`: kappa and recall for the coarse verdict, TP / FP / FN
  counts for each label.
- `questions.py`: loads and checks `rubric/questions.yaml`.
- `_registry.py`: what Inspect loads through the package's entry point.

Outside it:

- `data/download.py`: fetches and checks MFHHD.
- `analysis/`: scripts behind the heatmap (`agreement_heatmap.py`), Jev's
  fitted thresholds (`tune_jev.py`) and the calibration table (`calibration.py`).

`pip install -e ".[dev]"` adds the tools: `pytest tests` runs the tests
without API calls, and the code is formatted with `ruff format` and
type-checked with pyright (settings for both in `pyproject.toml`).

## Licences

The label definitions are quoted from the MFHHD paper for evaluation and
attribution. MFHHD remains under its authors' terms; HedBench only points to
it.
