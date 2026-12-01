# Align Where Meaning Lives
### Layer Selection and Saturation-Aware Alignment Scheduling for English–Turkish Transfer in Decoder-Only LLMs

MSc thesis code — improving an LLM for a low-resource language (Turkish).

Cross-lingual alignment training makes a model far better at matching a sentence to its
translation, but it changes the same weights the model uses to generate text. This
repository asks how much of that trade-off is unavoidable: **where** in the network
alignment should happen, and whether the cost to the model's existing abilities can be
reduced without giving up the alignment gain.

The main line of work is a fork of [MidAlign](https://github.com/dannigt/mid-align) — the
reference implementation of *Middle-Layer Representation Alignment for Cross-Lingual
Transfer in Fine-Tuned LLMs* ([arXiv:2502.14830](https://arxiv.org/abs/2502.14830)) —
reproduced on Turkish with **Qwen2.5-1.5B-Instruct** and extended with three components
developed here. That fork, its upstream code and its own `README.md` preserved unchanged,
is in [`midalign-qwen25/`](midalign-qwen25/). This file documents what was added on top
and how to reproduce it.

| | |
|---|---|
| [`midalign-qwen25/`](midalign-qwen25/) | **Main line.** The MidAlign fork and the thesis extensions. Everything below refers to this directory. |
| [`preliminary-qwen3/`](preliminary-qwen3/) | **Earlier line**, written from scratch on Qwen3-1.7B: continued pretraining and four alignment regimes. It also holds the data-preparation and layer-profiling scripts that both lines use. See its own [`README.md`](preliminary-qwen3/README.md). |
| `results/` | Qwen3-line results: layer profiles, evaluation JSON, the decontamination record. |
| `papers/` | Thesis proposal. |

> **This is research code.** Paths, SLURM partitions and account names are fixed for the
> cluster it ran on (LRZ AI Systems), and several scripts carry absolute `/dss/...`
> defaults. It will not run unmodified elsewhere. It is published so the method and the
> results can be inspected, not as a package.

---

## What was added

The cleanest answer is the commit history. Upstream MidAlign ends at `c3fa8ef`; everything
after it is this thesis, across both lines:

```bash
git log --oneline c3fa8ef..HEAD
```

| Component | Where | Flag |
|---|---|---|
| Bidirectional hard-negative margin loss | `midalign-qwen25/src/transformers/models/qwen2/modeling_qwen2.py` | `--alignment_loss_type margin --alignment_margin 0.10` |
| SAAS: per-objective optimisers + saturation-aware alignment LR | `midalign-qwen25/scripts/saas_trainer.py` | `--use_saas --saas_margin 0.1 --saas_acc_ema 0.9` |
| Retention KL against the frozen base | `midalign-qwen25/scripts/saas_trainer.py` | `--kl_beta 0.1` |

All three are **opt-in**. With no new flags, training behaves exactly as upstream
MidAlign does.

Alongside them, the alignment layer is **chosen by measurement** rather than assumed to be
the middle one — see [Choosing the alignment layer](#choosing-the-alignment-layer).

### Reproducing it, in order

Nothing under `data/`, `models/` or `logs/` is in git, so the data comes first. The
sections below are written to be followed top to bottom:

1. **[Building the data](#building-the-data)** — download CCMatrix EN–TR, filter and
   sample it to 200k pairs, convert to MidAlign's JSONL format, and fetch the evaluation
   sets. This is CPU work.
2. **[Choosing the alignment layer](#choosing-the-alignment-layer)** — profile the
   *untrained* base model layer by layer. This is the thesis's first claim and it is
   checkable in one job, before any training: layer 21 beats the geometric middle (14).
3. **[Running](#running)** — train. The upstream baseline and each extension are
   separate `sbatch` lines; a `smoke` mode runs the same configuration on a handful of
   steps if you only want to see it move.
4. **[Evaluation](#evaluation)** and **[Results](#results)** — score an adapter, and
   compare against the committed JSON.

For scale: a full one-epoch run at layer 21 took 23 minutes wall-clock on one H100
(3,125 optimiser steps), and scoring XNLI — the long pole in evaluation — took 12 minutes
there. The `sbatch` wrappers ask for 2 hours because the same jobs were also run on P100
and V100 nodes, where bf16 is emulated and everything is several times slower.

### Margin loss

Replaces InfoNCE with a two-directional hinge against the hardest in-batch negative:

```
d_i^fwd = S_ii − max_{j≠i} S_ij        d_j^bwd = S_jj − max_{i≠j} S_ij
L = ½ [ mean ReLU(m − d^fwd) + mean ReLU(m − d^bwd) ]
```

No temperature; the margin `m` is in cosine units. A pair already separated by `m`
contributes exactly zero loss **and** zero gradient, which is what SAAS's
step-skipping relies on.

### SAAS

Two AdamW states over the same LoRA parameters. The LM learning rate follows the
normal HF schedule; the alignment learning rate is driven by in-batch retrieval
accuracy instead:

```
lr_align = lr_min + (lr_max − lr_min) · (1 − acc_ema)
```

Requires `--gradient_accumulation_steps 1`: MidAlign flips the task flag every
micro-batch, so with accumulation > 1 one optimiser step mixes both objectives
into a single `.grad` buffer and two optimisers cannot separate them. The trainer
raises if this is violated. Alignment windows whose loss is exactly zero are
skipped rather than stepped on a zero gradient.

### Retention KL

On language-modelling steps only:

```
L_LM = L_CE + β · D_KL( p_base ‖ p_θ )
```

The teacher is the same model with the LoRA adapter disabled (`peft.disable_adapter()`),
so no second checkpoint is loaded. Averaged per token, padding excluded.

---

## Building the data

Nothing under `data/` or `models/` is in git. The training data is rebuilt in three
steps; the first two use the preparation scripts from the Qwen3 line.

Paths below are relative to the repository root. The scripts' own defaults are absolute
(`~/project/data/...`), which is where these directories lived on the cluster.

### 1. Raw bitext

CCMatrix EN–TR, downloaded directly (the `allenai/nllb` HF loader is script-based
and refused by `datasets` ≥ 4.0):

```bash
wget https://data.statmt.org/cc-matrix/en-tr.bitextf.tsv.gz \
     -O data/raw/en-tr.bitextf.tsv.gz    # ~3.1 GB
```

Format: `score <TAB> en <TAB> tr`, sorted by LASER score descending.

### 2. Filter and sample

```bash
python preliminary-qwen3/data_prep/prepare_nllb_align.py \
    --target_pairs 200000 --laser_min 1.06 \
    --ratio_min 0.33 --ratio_max 3.0 \
    --sample random --seed 42
```

Filters: LASER ≥ 1.06; EN/TR token-count ratio in [0.33, 3.0]; pairs overlapping the
Tatoeba, XNLI or FLORES evaluation sets removed; cross-split sentence overlap removed;
pair deduplication. Sampling is a **random reservoir over the whole ≥1.06 pool**, not
top-N — the top band is heavily religious text.

Output: `data/datasets/nllb_align_en_tr_200k_2k_2k/` (200,000 / 2,000 / 2,000 pairs,
parquet).

### 3. Convert to MidAlign format

```bash
python midalign-qwen25/scripts/convert_nllb_to_midalign.py \
    --src_dir data/datasets/nllb_align_en_tr_200k_2k_2k \
    --out_dir midalign-qwen25/data/nllb_tr
```

Produces JSONL in MidAlign's `contrastive_data_mode 2` format, one object per line:

```json
{"prefix": "", "text": "<TR>", "text_parallel_0": "<EN>", "text_parallel_1": "<TR>"}
```

Note that `text` (the language-modelling target) **is** the Turkish side of the pair.
The LM steps and the alignment steps see the same sentences; there is no separate
monolingual corpus in this line of experiments.

### Evaluation data

```bash
python preliminary-qwen3/data_prep/download_eval_datasets.py
```

Fetches Tatoeba EN-TR, XNLI-TR, EXAMS-TR, FLORES-200 (devtest) and Turkish Wikipedia
(`wikimedia/wikipedia`, config `20231101.tr`).

The perplexity set needs one more step — the held-out Wikipedia slice is
decontaminated against the monolingual training corpus:

```bash
python preliminary-qwen3/evaluation/measure_wiki_contamination.py \
    --wiki_n 53499 --ngram_tokens 20 --clean_threshold 0.10
```

This hashes every 20-token window of the training corpus, measures per-article n-gram
containment for the held-out slice, and writes the articles below 10% containment to
`wiki_clean_heldout` (52,615 of 53,499 articles survive). The per-article record is
committed as `results/wiki_contamination.csv`, so which articles were dropped — and why —
can be checked without rebuilding the corpus.

---

## Choosing the alignment layer

The layer is not assumed — it is measured on the **untrained base model**, before any
training, so that neither the training pairs nor the evaluation sets influence the choice.
The profiling script belongs to the Qwen3 line and was reused unchanged:

```bash
sbatch preliminary-qwen3/scripts/layer_profile.sh Qwen/Qwen2.5-1.5B-Instruct
```

For every layer it mean-pools the hidden states over non-padding tokens, L2-normalises,
and scores the 2,000 pairs of the NLLB **validation** split with LASER ratio-margin
(k = 4), reporting two quantities: bidirectional retrieval R@1, and the mean margin
score of the correct pairs.

Selection uses R@1 only. The margin score saturates at 0.999–1.000 across layers 2–21 —
the pooled representations sit in a narrow cone where even unrelated sentences are highly
similar, so a correct pair is indistinguishable from its nearest neighbours and the
criterion cannot separate one layer from another. For Qwen2.5-1.5B-Instruct, R@1 peaks at
**layer 21** (0.225), against 0.159 at the geometric middle (layer 14) and 0.015 at the
output layer (28).

The profile is committed, both the numbers and the figure:

```
results/layer_profile/Qwen_Qwen2.5-1.5B-Instruct_layer_profile.csv
results/layer_profile/Qwen_Qwen2.5-1.5B-Instruct_layer_profile.png
```

Layers 14 (what MidAlign would pick) and 28 (output layer) were trained as well, so the
rule could be tested rather than merely applied.

---

## Running

**The commands in this section and the next assume `cd midalign-qwen25` first.** The
wrappers resolve their own absolute `ROOT`, but `#SBATCH --output=logs/...` is relative to
wherever `sbatch` was invoked, so submitting from the repository root scatters job logs.

Environment setup is in upstream's [`README.md`](midalign-qwen25/README.md) plus
`environment.yml`. Two pins are easy to miss and break the install:

- `mkl==2024.0.0` — mkl 2025 removed a symbol torch 2.3.1 imports
- `hf-mtask-trainer==0.0.2a2` — the PyPI-latest 0.0.5 passes `processing_class` to
  `Trainer.__init__`, which this 4.44 fork does not accept

After any `pip install`, restore the editable fork: `pip install -e . --no-deps`.
Verify with `from transformers import AlternateTrainer, JointTrainer`.

Training. The SAAS wrapper takes
`<layer> <mode full|smoke> <saas on|off> <loss infonce|margin> <margin> <kl_beta>`:

```bash
# upstream MidAlign baseline, layer 21
sbatch scripts/train_qwen25_tr.sh 21

# SAAS with MidAlign's own InfoNCE loss kept — isolates the scheduling
# from the loss change, and is the row that shows the two are separable
sbatch scripts/train_qwen25_tr_saas.sh 21 full on infonce   # margin arg unused here

# SAAS + margin loss
sbatch scripts/train_qwen25_tr_saas.sh 21 full on margin 0.10 0

# SAAS + margin + retention KL
sbatch scripts/train_qwen25_tr_saas.sh 21 full on margin 0.10 0.1
```

Configurations that were explored and did not become part of the method — summing the two
objectives instead of alternating them (`--joint_training`, with and without
`--dynamic_lambda`), and the paper's τ = 1.5 — are left in the code and in `results/`, but
are not documented here. `scripts/train_qwen25_tr_joint*.sh` and
`scripts/train_qwen25_tr_tau15.sh` are the wrappers.

---

## Evaluation

One wrapper scores an adapter on everything, taking the directory name under `models/`:

```bash
sbatch scripts/eval_adapter.sh qwen25-1.5b-saas-l21-margin0.10
```

The individual scripts behind it:

| Script | What it measures |
|---|---|
| `scripts/eval_retrieval.py` | Tatoeba and FLORES-200 R@1, both raw cosine and LASER ratio-margin (k=4), both directions |
| `scripts/eval_generative.py` | Turkish perplexity (held-out Wikipedia, token-weighted, bootstrap CI), EXAMS-TR and XNLI-TR with and without contextual calibration |
| `scripts/eval_retrieval_matrix.py` | Retrieval of a *trained* model read at layers other than the one it was aligned at — the post-training counterpart to the base-model profile above |
| `scripts/eval_xnli.py` | XNLI test scoring with per-class recall and confusion matrix |
| `scripts/finetune_xnli.py` | Second-stage supervised XNLI fine-tuning, used as a capacity probe |
| `scripts/diag_grad_norms.py` | Gradient norm of each objective at a given layer, measured separately — used to check how far apart the two scales are before weighting them |

SLURM wrappers for all of the above are the matching `scripts/*.sh` files.

---

## Results

Alignment at layer 21, Qwen2.5-1.5B-Instruct. Retrieval is R@1 with LASER ratio-margin,
averaged over both directions; perplexity is the decontaminated held-out Turkish Wikipedia
slice. The multiple-choice tasks are given **both** ways, because the gap between them is
itself a finding — see the note below the table.

| Configuration | Tatoeba | FLORES | TR PPL ↓ | EXAMS raw | EXAMS cal | XNLI raw | XNLI cal |
|---|---|---|---|---|---|---|---|
| Base, no alignment | 0.116 | 0.343 | **12.71** | 0.362 | **0.380** | **0.548** | **0.598** |
| MidAlign, InfoNCE | 0.912 | 0.992 | 14.89 | 0.304 | 0.362 | 0.391 | 0.438 |
| + SAAS, InfoNCE kept | 0.944 | **0.996** | 13.89 | 0.296 | 0.319 | 0.371 | 0.404 |
| + SAAS + margin | **0.954** | 0.996 | 13.12 | 0.372 | 0.375 | 0.351 | 0.407 |
| + SAAS + margin + KL (β=0.1) | 0.948 | 0.996 | 13.35 | **0.375** | 0.357 | 0.374 | 0.415 |

Alignment works: retrieval goes from near-zero to ceiling. It is not free: perplexity and
zero-shot classification both degrade.

The rows are an ablation, which separates the two extensions. Keeping MidAlign's own
InfoNCE loss and changing *only* the scheduling recovers 1.0 perplexity points
(14.89 → 13.89), so the gain is not an artefact of the new loss. Swapping in the margin
loss recovers a further 0.77 (→ 13.12) and gives the best retrieval at the same time.

**SAAS + margin is the best configuration found in this work**: the highest retrieval of
any run and the lowest perplexity of any aligned run. Adding retention KL on top of it
reaches 13.35, so the KL term did not improve on that combination here.

95% bootstrap intervals for perplexity: base [12.32, 13.12], MidAlign [14.43, 15.42],
SAAS+InfoNCE [13.48, 14.32], SAAS+margin [12.75, 13.53], SAAS+margin+KL [12.97, 13.77].

XNLI does not follow. It stays near 0.41 in every configuration, against 0.598 for the base
model, and the term that fixes perplexity leaves it untouched. Perplexity damage scales with
the alignment layer's depth and responds to an explicit retention term; the classification
damage does neither. The thesis treats that dissociation as its central negative result.

FLORES is saturated above 0.99 and no longer separates the configurations; Tatoeba and
perplexity are the informative columns.

**Why both raw and calibrated are shown.** Calibration (Zhao et al., 2021) shifts each
label's score by its mean log-probability on content-free inputs (`"N/A"`, `""`,
`"[MASK]"`). It is not a cosmetic correction here: on XNLI it lifts every row by 3.4 to
5.7 points, and on EXAMS it moves them *in different directions* — up 5.9 for MidAlign,
up 0.3 for SAAS+margin, down 1.8 for SAAS+margin+KL.

Because the shift is unequal, the ranking depends on which column is read, and it does so
exactly where it matters most. On EXAMS, raw accuracy says SAAS+margin **beats** the
unaligned base model (0.372 vs 0.362) — alignment for free. Calibrated accuracy reverses it
(0.375 vs 0.380): the base model is still ahead, and the apparent gain was the aligned
model's per-letter prior happening to match the answer key more often. The calibrated
column is the one the thesis reports, for this reason. EXAMS has only 392 examples, so
differences of a few points there are within noise either way; XNLI has 5,010.

A second methodological point: retrieval must be scored with **ratio-based margin** rather
than raw cosine, because pooled LLM representations are strongly affected by hubness. Both
are reported by `eval_retrieval.py`; the tables use the margin variant.

### Reading the committed JSON

Results land in `midalign-qwen25/results/` as JSON, one file per adapter per task. Two
caveats:

- **Not every thesis number is here.** The calibrated XNLI figures for the base model
  (0.598) and for the MidAlign baseline at layer 21 (0.438) were produced before the
  result files were restructured and survive only in the job logs, which are not in git.
  `results/xnli_diag/` holds a 1,500-example re-run of the base model (0.601) rather than
  the full 5,010-example score.
- **Some adapters were scored more than once.** Where a configuration was evaluated twice,
  the table reports the run the thesis uses, which is not always the file left in
  `results/`. The perplexity and EXAMS figures for SAAS + margin + KL are the ones from
  job `5903643`, logged rather than committed; the JSON under `results/` holds a later
  re-score of the same adapter.
- **The GPUs were not uniform.** Most early evaluations ran on V100 and P100 nodes, where
  bf16 is emulated rather than native; the SAAS runs at layer 21 were re-scored on H100.
  For one adapter measured on both, calibrated XNLI differed by 0.041 — large enough that
  base-to-aligned XNLI gaps mixing the two should be treated as approximate. The result
  files do not record the node; that is recoverable only from the SLURM logs.

---

## Licence and attribution

`midalign-qwen25/` is a derivative of [dannigt/mid-align](https://github.com/dannigt/mid-align),
which carries no licence file; it is published here with attribution for research
transparency. Please cite the original paper for the method:

> Liu & Niehues (2025). *Middle-Layer Representation Alignment for Cross-Lingual
> Transfer in Fine-Tuned LLMs.* arXiv:2502.14830

Data sources: CCMatrix / NLLB (Schwenk et al., 2021; NLLB Team, 2022), Cosmos Turkish
Corpus v1.0 (COSMOS AI Research Group, Yıldız Technical University), FLORES-200, Tatoeba,
XNLI, EXAMS-TR.
