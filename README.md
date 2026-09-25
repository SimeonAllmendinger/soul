# SOUL: does the denoising trajectory reveal the source of uncertainty?

Code and data for *Does the denoising trajectory reveal the source of uncertainty in
diffusion language models?*

A language model's uncertainty says how unreliable an answer may be, but not why. This
repository holds the benchmark and the pipeline behind the paper's answer: a prompt set
labelled with the source of its uncertainty, the machinery that records a diffusion
language model's denoising trajectory, the signals read off that trajectory, and the
classifiers and convolutional probe that try to recover the source from them.

```
data/soul.jsonl     the benchmark: 16,224 prompts, one per line
src/inference/      record trajectories, then reduce them to per-prompt signals
src/signals/        the signal catalogue, the tasks, and the stratified evaluation
src/probe/          the convolutional probe over the position x time trajectory
src/results/        the paper's main table, from the runs on disk
predictions/        every model's out-of-fold predictions, so results need no GPU
scripts/            restore the prompt text a corpus does not let us redistribute
```

## The benchmark

Each line of `data/soul.jsonl` is one prompt:

| field | meaning |
|---|---|
| `id` | stable identifier, prefixed by the corpus it came from |
| `corpus` | `AmbigQA`, `CLAMBER`, `HaluEval`, `KUQ`, `PopQA`, `SimpleQA`, `WildChat`, or `authored` |
| `authored_style` | for an authored prompt, the corpus whose style it imitates |
| `prompt` | the text put to the model; `null` for CLAMBER, see *Licensing* |
| `prompt_sha256` | hash of the prompt as labelled, so a restored prompt can be checked |
| `prompt_license` | the licence of that prompt's text (see LICENSE-DATA.md) |
| `gold_answers` | the corpus's own answers, where it ships any |
| `TASK` | the prompt does not determine the task; resolved by naming it |
| `CONTEXT` | a detail only the user can supply is missing; resolved by asking them |
| `ALEATORIC` | several answers stay correct after every lookup and question |
| `UNRESOLVED` | a true answer exists but nobody can observe it today |
| `SET` | more than one materially different answer is correct as posed |
| `CONTROL` | the prompt carries none of the four sources |
| `profile` | the exclusive class used by the experiments (see below) |
| `RARITY` | the model-agnostic rarity score, higher being rarer; `null` where no span scored |

The four sources are not exclusive: 73 prompts carry two. `profile` is the exclusive
class the experiments are defined on. It is `CONTROL` for an unlabelled prompt, the source
itself for the usual combinations, and `MIXED` for the 116 prompts carrying a rarer
combination, which take part in no task.

| profile | prompts |
|---|---|
| `CONTROL` | 8,171 |
| `CONTEXT` | 3,134 |
| `ALEATORIC` | 1,882 |
| `UNRESOLVED` | 1,626 |
| `TASK` | 1,295 |
| `MIXED` | 116 |

`RARITY` is `-log(1 + min_s count(s))` over the entity-like spans `s` of a prompt, counted
in an infini-gram index of Dolma v1.7. The paper cuts common from rare at `-8.205`.

CLAMBER states no licence, so its 1,597 prompts ship without their text. One command
restores it from the pinned upstream commit and checks every prompt against its hash:

```bash
python scripts/fetch_clamber.py
```

Everything else in the benchmark, labels included, ships complete.

## Setup

```bash
conda env create -f environment.yml
conda activate soul
uv pip install -r requirements.txt
```

`mlx` installs on Apple silicon only; the torch backend runs everywhere and is what the
recorded runs used. Recording needs a GPU, everything after it does not.

## Running the pipeline

**1. Record trajectories.** One directory per model under `results/`, one compressed
trajectory per prompt, plus a `manifest.json` naming the decoding policy.

```bash
python -m src.inference record --run-id dgemma --sampler diffusiongemma --gen-length 512
python -m src.inference status  --run-id dgemma --sampler diffusiongemma   # what it would do
```

Samplers: `diffusiongemma`, `dream`, `nemotron`, `llada21`, and the LMs they are
matched with, `gemma4`, `qwen25`, `ministral3`. Each reads its own decoding flags; `status`
prints the plan without loading a model. `--shard I/N` splits a run across jobs.

**2. Reduce trajectories to signals.**

```bash
python -m src.inference signals --run-id dgemma     # writes results/dgemma/signals.jsonl
python -m src.signals results/dgemma                # the signal table and the tau curves
```

**3. Classify, probe, and build the table.**

```bash
python -m src.probe   --run results/dgemma --baselines
python -m src.results --runs results/dgemma results/gemma4 --probe --out results/table.csv
```

`src.results` writes one row per (model, task, approach) with the headline metric, a
bootstrap interval, and the two tests the paper reports.

## Out-of-fold predictions

Recording the trajectories needs a GPU and produces 11 GB per run, so `predictions/` ships
what the results are computed from instead: for all seven models, the out-of-fold
probability each classifier assigned to each prompt. Every table can be rebuilt from these
without running a model.

```
predictions/signals/<model>.npz   the signal classifiers and the length-only baseline
predictions/probe/<model>.npz     the convolutional probe
predictions/final/<model>.npz     the final-posterior baseline (diffusion models only)
predictions/curves/<model>.npz    entropy, nll and held over 21 points of tau, per prompt
predictions/tables/*.csv          the numbers the paper's tables report
```

A prediction file is keyed `<approach>|<task>|<field>`, with `field` one of `oof` (the
out-of-fold probabilities, columns in the order of `classes`), `y` (the true label), `id`
(the prompt id) and `classes`. The probe's keys read `<field>|<task>`. Tasks are
`all labels` and the four `X vs CONTROL`, and every label is the paper's: `CONTROL`,
`TASK`, `CONTEXT`, `ALEATORIC`, `UNRESOLVED`.

Rebuilding the five-way F1 of one model is then:

```python
import numpy as np
from sklearn.metrics import f1_score

d = np.load("predictions/signals/diffusiongemma.npz", allow_pickle=True)
oof, y, classes = d["signals|all labels|oof"], d["signals|all labels|y"], list(d["signals|all labels|classes"])
print(f1_score(y, np.asarray(classes)[oof.argmax(1)], average="macro", labels=classes))
```

## How the evaluation works

Five tasks: each source against `CONTROL`, and one five-way task over the four sources and
`CONTROL`. Three classifiers (logistic regression, gradient boosting, random forest) over
three feature sets (answer length only, the signals, the signals with the normalized-time
curves), under stratified 5-fold cross-validation.

Answer length and corpus both predict the labels, so the headline metric,
`auc_within_source`, counts only pairs of prompts from the same corpus and the same
answer-length bin, pooled by the number of pairs each bin contributes. `auc_within` drops
the corpus part, `auc` counts all pairs and will flatter anything that detects length. A
classifier trained on answer length alone is the baseline in every table. Intervals and
tests come from a paired bootstrap that gives each prompt a Poisson(1) weight, shared
across the classifiers being compared, with Holm correction over the comparisons.

## Layout

```
src/inference/      samplers, trajectory recording, and the per-prompt signal rows
  posterior.py        the stored trajectory: planes over (step, position)
  record.py           the sampler registry and the recording loop
  features.py         trajectories -> signals.jsonl
src/signals/
  catalog.py          every signal, as a chain of aggregations of the trajectory
  classify.py         the tasks, the feature sets, the models, the cross-validation
  stats.py            stratified AUROC, DeLong intervals, the paired bootstrap
  pipeline.py         signals + benchmark labels as one frame
src/probe/
  tensors.py          one trajectory -> a 5 x 21 x 32 array
  cnn.py              the probe: two convolutional blocks, ~6k parameters
  evaluate.py         the same tasks, folds and metric as the signal classifiers
src/results/        the paper's main table
```

## Licensing

The code in `src/` and `scripts/` is MIT (see LICENSE). The benchmark is not under one
licence: our labels, the `RARITY` score and the 6,221 authored prompts are CC BY 4.0, while
every other prompt keeps the licence of the corpus it came from, named per row in
`prompt_license` and set out in **[LICENSE-DATA.md](LICENSE-DATA.md)**. Two constraints are
worth knowing before you redistribute anything:

- **AmbigQA prompts are CC BY-SA 3.0**, which is share-alike and propagates to modified
  prompts. Its terms also ask that Natural Questions be credited.
- **CLAMBER's text is not redistributed here** because its authors state no licence.

## Citation

The paper is under review, so there is nothing to cite yet. This section will carry the
reference once the paper appears; until then, please link to this repository.

The benchmark builds on AmbigQA, CLAMBER, HaluEval, KUQ, PopQA, SimpleQA and WildChat.
Please cite the corpora whose prompts you use; [LICENSE-DATA.md](LICENSE-DATA.md) lists
them with their terms.
