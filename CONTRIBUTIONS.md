# MidAlign on Turkish — thesis extensions

This directory is a fork of [dannigt/mid-align](https://github.com/dannigt/mid-align),
the reference implementation of *Middle-Layer Representation Alignment for
Cross-Lingual Transfer in Fine-Tuned LLMs* ([arXiv:2502.14830](https://arxiv.org/abs/2502.14830)).

It reproduces that method on Turkish with **Qwen2.5-1.5B-Instruct** and adds four
components developed for this thesis. The upstream code and its own `README.md`
are preserved unchanged; everything below describes what was added on top.

> **This is research code.** Paths, SLURM partitions and account names are fixed
> for the cluster it ran on (LRZ AI Systems). It will not run unmodified elsewhere.
> It is published so the method and the results can be inspected, not as a package.

---

## What was added

The cleanest answer is the commit history. Upstream ends at `c3fa8ef`; everything
after it is this thesis:

```bash
git log --oneline c3fa8ef..HEAD
```

| Component | Where | Flag |
|---|---|---|
| Bidirectional hard-negative margin loss | `src/transformers/models/qwen2/modeling_qwen2.py` | `--alignment_loss_type margin --alignment_margin 0.10` |
| SAAS: per-objective optimisers + saturation-aware alignment LR | `scripts/saas_trainer.py` | `--use_saas --saas_margin 0.1 --saas_acc_ema 0.9` |
| Retention KL against the frozen base | `scripts/saas_trainer.py` | `--kl_beta 0.1` |
| Joint loss with dynamic λ balancing | `src/transformers/trainer.py` (`JointTrainer`) | `--joint_training --dynamic_lambda` |

All four are **opt-in**. With no new flags, training behaves exactly as upstream
MidAlign does.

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

## Choosing the alignment layer

The layer is not assumed — it is measured on the **untrained base model**, before any
training, so that neither the training pairs nor the evaluation sets influence the choice.
The profiling script lives on the other side of this repository, because it was written
for the Qwen3 line first and reused unchanged:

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

Output: `preliminary-qwen3/results/layer_profile/Qwen_Qwen2.5-1.5B-Instruct_layer_profile.{csv,png}`

Layers 14 (what MidAlign would pick) and 28 (output layer) were trained as well, so the
rule could be tested rather than merely applied.

## Evaluation

| Script | What it measures |
|---|---|
| `scripts/eval_retrieval.py` | Tatoeba and FLORES-200 R@1, both raw cosine and LASER ratio-margin (k=4), both directions |
| `scripts/eval_generative.py` | Turkish perplexity (held-out Wikipedia, token-weighted, bootstrap CI), EXAMS-TR and XNLI-TR with and without contextual calibration |
| `scripts/eval_retrieval_matrix.py` | Retrieval of a *trained* model read at layers other than the one it was aligned at — the post-training counterpart to the base-model profile above |
| `scripts/eval_xnli.py` | XNLI test scoring with per-class recall and confusion matrix |
| `scripts/finetune_xnli.py` | Second-stage supervised XNLI fine-tuning, used as a capacity probe |
| `scripts/diag_grad_norms.py` | Per-objective gradient norms, used to calibrate the joint-loss λ |

Multiple-choice tasks are reported **calibrated** as well as raw. Calibration follows
Zhao et al. (2021): each label's score is shifted by its mean log-probability on
content-free inputs (`"N/A"`, `""`, `"[MASK]"`). This matters — uncalibrated scores
are dominated by a per-letter prior that is present even in the untrained base model.

SLURM wrappers for all of the above are the matching `scripts/*.sh` files.

---

## Building the data

Nothing under `data/` or `models/` is in git. The training data is rebuilt in three
steps, the first two of which live in the `preliminary-qwen3/` directory of this
repository.

### 1. Raw bitext

CCMatrix EN–TR, downloaded directly (the `allenai/nllb` HF loader is script-based
and refused by `datasets` ≥ 4.0):

```bash
wget https://data.statmt.org/cc-matrix/en-tr.bitextf.tsv.gz \
     -O preliminary-qwen3/data/raw/en-tr.bitextf.tsv.gz    # ~3.1 GB
```

Format: `score <TAB> en <TAB> tr`, sorted by LASER score descending.

### 2. Filter and sample

```bash
python preliminary-qwen3/data/prepare_nllb_align.py \
    --target_pairs 200000 --laser_min 1.06 \
    --ratio_min 0.33 --ratio_max 3.0 \
    --sample random --seed 42
```

Filters: LASER ≥ 1.06; EN/TR token-count ratio in [0.33, 3.0]; pairs overlapping the
Tatoeba, XNLI or FLORES evaluation sets removed; cross-split sentence overlap removed;
pair deduplication. Sampling is a **random reservoir over the whole ≥1.06 pool**, not
top-N — the top band is heavily religious text.

Output: `preliminary-qwen3/data/datasets/nllb_align_en_tr_200k_2k_2k/`
(200,000 / 2,000 / 2,000 pairs, parquet).

### 3. Convert to MidAlign format

```bash
python scripts/convert_nllb_to_midalign.py \
    --src_dir ../preliminary-qwen3/data/datasets/nllb_align_en_tr_200k_2k_2k \
    --out_dir data/nllb_tr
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
python preliminary-qwen3/data/download_eval_datasets.py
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
`wiki_clean_heldout` (52,615 of 53,499 articles survive).

---

## Running

Environment setup is in upstream's `README.md` plus `environment.yml`. Two pins are
easy to miss and break the install:

- `mkl==2024.0.0` — mkl 2025 removed a symbol torch 2.3.1 imports
- `hf-mtask-trainer==0.0.2a2` — the PyPI-latest 0.0.5 passes `processing_class` to
  `Trainer.__init__`, which this 4.44 fork does not accept

After any `pip install`, restore the editable fork: `pip install -e . --no-deps`.
Verify with `from transformers import AlternateTrainer, JointTrainer`.

Training, via the SLURM wrapper
(`<layer> <mode> <saas on|off> <loss infonce|margin> <margin> <kl_beta>`):

```bash
# upstream MidAlign baseline, layer 21
sbatch scripts/train_qwen25_tr.sh 21

# SAAS + margin loss
sbatch scripts/train_qwen25_tr_saas.sh 21 full on margin 0.10 0

# SAAS + margin + retention KL
sbatch scripts/train_qwen25_tr_saas.sh 21 full on margin 0.10 0.1
```

Evaluation:

```bash
sbatch scripts/eval_adapter.sh qwen25-1.5b-saas-l21-margin0.10
```

Results land in `results/` as JSON and are committed, so the numbers in the thesis can
be checked without re-running anything.

---

## Licence and attribution

The upstream repository carries no licence file. This fork is a derivative work
produced for an MSc thesis, published with attribution for research transparency.
Please cite the original paper for the method:

> Liu & Niehues (2025). *Middle-Layer Representation Alignment for Cross-Lingual
> Transfer in Fine-Tuned LLMs.* arXiv:2502.14830
