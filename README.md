# SOUL: does the denoising trajectory reveal the source of uncertainty?

Code and data for *Does the denoising trajectory reveal the source of uncertainty in
diffusion language models?*

Uncertainty estimates indicate how unreliable a language model's answer may be, but not
which source causes the uncertainty. This repository contains the SOUL benchmark, in which
prompts are labelled with their source of uncertainty, and the code to record the denoising
trajectory of diffusion language models, compute signals from it, and predict the source with
classifiers and a convolutional probe.

```
data/soul.jsonl     the benchmark: 16,224 prompts, one per line
src/inference/      recording of trajectories and reduction to per-prompt signals
src/signals/        signal catalogue, tasks, and stratified evaluation
src/probe/          convolutional probe over the position x time trajectory
src/results/        the paper's main table, computed from recorded runs
predictions/        out-of-fold predictions of all models; reproduces the results without a GPU
scripts/            restores prompt text that cannot be redistributed
```

## The benchmark

Each line of `data/soul.jsonl` is one prompt:

| field | meaning |
|---|---|
| `id` | stable identifier, prefixed by the corpus it came from |
| `corpus` | `AmbigQA`, `CLAMBER`, `HaluEval`, `KUQ`, `PopQA`, `SimpleQA`, `WildChat`, or `authored` |
| `authored_style` | for an authored prompt, the corpus whose style it imitates |
| `prompt` | the prompt text; `null` for CLAMBER, see *Licensing* |
| `prompt_sha256` | hash of the labelled prompt, used to verify restored prompts |
| `prompt_license` | the licence of that prompt's text (see LICENSE-DATA.md) |
| `gold_answers` | the corpus's reference answers, where available |
| `TASK` | the prompt does not determine the task; resolved by naming it |
| `CONTEXT` | a detail that only the user can supply is missing; resolved by asking the user |
| `ALEATORIC` | several answers remain correct after any lookup or clarification |
| `UNRESOLVED` | a true answer exists but cannot be observed today |
| `SET` | more than one materially different answer is correct as posed |
| `CONTROL` | the prompt has none of the four sources |
| `profile` | the exclusive class used in the experiments (see below) |
| `RARITY` | model-agnostic rarity score, higher values are rarer; `null` if no span was scored |

The four sources are not mutually exclusive: 73 prompts have two. The experiments use the
exclusive class `profile`. It is `CONTROL` for prompts without a source, the source itself for
the common label combinations, and `MIXED` for the 116 prompts with a rarer combination, which
are excluded from all tasks.

| profile | prompts |
|---|---|
| `CONTROL` | 8,171 |
| `CONTEXT` | 3,134 |
| `ALEATORIC` | 1,882 |
| `UNRESOLVED` | 1,626 |
| `TASK` | 1,295 |
| `MIXED` | 116 |

`RARITY` is `-log(1 + min_s count(s))` over the entity-like spans `s` of a prompt, counted
in an infini-gram index of Dolma v1.7. The paper separates common from rare prompts at `-8.205`.

CLAMBER states no licence, so its 1,597 prompts are distributed without their text. The
following command restores the text from the pinned upstream commit and verifies each prompt
against its hash:

```bash
python scripts/fetch_clamber.py
```

All other prompts and all labels are included.

## Setup

```bash
conda env create -f environment.yml
conda activate soul
uv pip install -r requirements.txt
```

`mlx` is available on Apple silicon only. The torch backend runs on all platforms and was used
for the recorded runs. Only the recording step requires a GPU.

## Running the pipeline

**1. Record trajectories.** One directory per model under `results/`, one compressed
trajectory per prompt, and a `manifest.json` with the decoding parameters.

```bash
python -m src.inference record --run-id dgemma --sampler diffusiongemma --gen-length 512
python -m src.inference status  --run-id dgemma --sampler diffusiongemma   # preview
```

Samplers: the diffusion models `diffusiongemma`, `dream`, `nemotron` and `llada21`, and the
autoregressive baselines `gemma4`, `qwen25` and `ministral3`. Decoding flags are specific to
each sampler. `status` reports what a run would record without loading a model, and
`--shard I/N` splits a run across jobs.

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

`src.results` writes one row per (model, task, approach) with `auc_within_source`, a bootstrap
interval, and the two tests reported in the paper.

## Out-of-fold predictions

Recording requires a GPU and produces 11 GB per run. `predictions/` therefore contains the
out-of-fold probabilities that each classifier assigned to each prompt, for all seven models.
All tables can be reproduced from these files without running a model.

```
predictions/signals/<model>.npz   the signal classifiers and the length-only baseline
predictions/probe/<model>.npz     the convolutional probe
predictions/final/<model>.npz     the final-posterior baseline (diffusion models only)
predictions/curves/<model>.npz    entropy, nll and held over 21 points of tau, per prompt
predictions/tables/*.csv          the values reported in the paper's tables
```

A prediction file is keyed `<approach>|<task>|<field>`, with `field` one of `oof` (the
out-of-fold probabilities, columns in the order of `classes`), `y` (the true label), `id`
(the prompt id) and `classes`. The probe's keys read `<field>|<task>`. Tasks are
`all labels` and the four `X vs CONTROL`, and the labels are those of the paper:
`CONTROL`, `TASK`, `CONTEXT`, `ALEATORIC`, `UNRESOLVED`.

For example, the five-way F1 of one model is computed as follows:

```python
import numpy as np
from sklearn.metrics import f1_score

d = np.load("predictions/signals/diffusiongemma.npz", allow_pickle=True)
oof, y, classes = d["signals|all labels|oof"], d["signals|all labels|y"], list(d["signals|all labels|classes"])
print(f1_score(y, np.asarray(classes)[oof.argmax(1)], average="macro", labels=classes))
```

## Evaluation

There are five tasks: each source against `CONTROL`, and a five-way task over the four sources
and `CONTROL`. Three classifiers (logistic regression, gradient boosting, random forest) are
trained on three feature sets (answer length only, signals, signals with normalized-time
curves) under stratified 5-fold cross-validation.

Answer length and corpus are both associated with the labels. `auc_within_source` therefore
counts only pairs of prompts from the same corpus and the same answer-length bin, pooled by the
number of pairs per bin. `auc_within` controls for answer length only. `auc` counts all pairs
and is confounded by both. A classifier trained on answer length alone serves as the baseline.
Intervals and tests are based on a paired bootstrap in which each prompt receives a Poisson(1)
weight shared by all compared classifiers, with Holm correction over the comparisons.

## Layout

```
src/inference/      samplers, trajectory recording, and the per-prompt signal rows
  posterior.py        storage format: planes over (step, position)
  record.py           sampler registry and recording loop
  features.py         trajectories -> signals.jsonl
src/signals/
  catalog.py          definitions of all signals
  classify.py         tasks, feature sets, models, cross-validation
  stats.py            stratified AUROC, DeLong intervals, paired bootstrap
  pipeline.py         joins signals and benchmark labels
src/probe/
  tensors.py          converts a trajectory to a 5 x 21 x 32 array
  cnn.py              two convolutional blocks, ~6k parameters
  evaluate.py         same tasks, folds and metrics as the signal classifiers
src/results/        the paper's main table
```

## Licensing

The code in `src/` and `scripts/` is released under the MIT licence (see LICENSE). The
benchmark has no single licence. Our labels, the `RARITY` score and the 6,221 authored prompts
are released under CC BY 4.0. All other prompts retain the licence of their corpus, which is
given per row in `prompt_license` and described in [LICENSE-DATA.md](LICENSE-DATA.md). Two
constraints apply to redistribution:

- AmbigQA prompts are licensed under CC BY-SA 3.0. The share-alike condition extends to
  modified prompts, and the terms require crediting Natural Questions.
- The text of the CLAMBER prompts is not redistributed, because its authors state no licence.

## Citation

The paper has been accepted at ICLR 2027. The reference will be added here once the arXiv
version is available. Until then, please link to this repository.

The benchmark builds on AmbigQA, CLAMBER, HaluEval, KUQ, PopQA, SimpleQA and WildChat.
Please also cite the corpora whose prompts you use; [LICENSE-DATA.md](LICENSE-DATA.md) lists
them with their terms.
