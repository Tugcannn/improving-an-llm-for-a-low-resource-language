# Preliminary experiments — Qwen3-1.7B

The first line of experiments for this thesis, written from scratch (no upstream code).
It establishes the Turkish data pipeline and tests cross-lingual alignment on
**Qwen3-1.7B-Base** in four different training regimes.

These runs are called *preliminary* because of what they showed about evaluation rather
than about alignment: the Qwen3 base and continued-pretraining checkpoints cannot perform
zero-shot NLI above chance, which makes the downstream cost of alignment unmeasurable on
this model. That finding is what moved the main line of the thesis to an
instruction-tuned model — see [`../midalign-qwen25/`](../midalign-qwen25/).

The data-preparation and layer-profiling scripts here are also used by the main line.

---

## Data

| Script | Builds |
|---|---|
| `data_prep/prepare_cosmos_lm.py` | Monolingual Turkish LM set from Cosmos Turkish Corpus v1.0 — ~492M tokens packed into 1,024-token blocks, document-level leak-free split |
| `data_prep/prepare_nllb_align.py` | EN–TR parallel set from CCMatrix: LASER ≥ 1.06, token ratio 0.33–3.0, evaluation-set overlap removed, random reservoir sample (seed 42) → 200k / 2k / 2k pairs |
| `data_prep/download_eval_datasets.py` | Tatoeba EN-TR, XNLI-TR, EXAMS-TR, FLORES-200 devtest, Turkish Wikipedia |
| `evaluation/measure_wiki_contamination.py` | Decontaminated perplexity set: 20-token n-gram containment against the training corpus, articles above 10% removed (53,499 → 52,615) |

Nothing under `data/`, `models/` or `logs/` is in git; these scripts rebuild them.

---

## Layer profiling

Before training anything, the base model is profiled layer by layer on the 2,000-pair
validation split of the parallel data:

```bash
sbatch scripts/layer_profile.sh Qwen/Qwen3-1.7B-Base
sbatch scripts/layer_profile.sh Qwen/Qwen2.5-1.5B-Instruct   # used by the main line
```

Mean-pooled, L2-normalised hidden states scored with LASER ratio-margin (k = 4); reports
bidirectional R@1 and the mean margin of correct pairs. Qwen3-1.7B-Base peaks at
**layer 18**; Qwen2.5-1.5B-Instruct peaks at **layer 21**. In both cases the margin
criterion saturates near 1.0 across the intermediate layers and is not usable for
selection — only R@1 separates the layers.

---

## Training regimes

All four use the same parallel data (200k pairs, 1.2 epochs ≈ 240k pair draws), the same
symmetric InfoNCE alignment loss (τ = 0.07, batch 64, 63 in-batch negatives), and the same
optimiser settings (AdamW, lr 1e-5, 3% warmup, weight decay 0.1, seed 42, bf16).

| Regime | Script | Starts from | Objectives | Optimiser steps |
|---|---|---|---|---|
| **Continued pretraining** | `scripts/train_cosmos.sh` | Qwen3-1.7B-Base | monolingual LM only | 7,509 |
| **Alternating** | `scripts/train_alternating.sh` | Qwen3-1.7B-Base | `mono → mono → align` (2:1), mono from Cosmos | 11,265 |
| **Parallel-data alternating** | `scripts/train_parallel_alternating.sh` | Qwen3-1.7B-Base | `mono_tr → mono_en → align` (1:1:1), all from the parallel pairs | 11,250 |
| **LoRA-scoped alignment** | `scripts/train_lora_align.sh` | frozen CPT model | alignment only, LoRA on blocks 1…L (5.6M params) | 3,750 |
| **Retrieval head** | `scripts/train_head.sh` | frozen CPT model | alignment only, trainable copy of one decoder layer as a side branch | 3,750 |

Two points worth noting, since they are easy to misread:

- The alternating regimes are **not** "CPT first, then alignment". They start from the raw
  base checkpoint and interleave both objectives from the beginning. The CPT run is a
  sibling control with a matched monolingual budget (7,509 vs 7,510 mono steps), not a
  prior stage.
- The LoRA and retrieval-head regimes **are** sequential: they load the finished CPT model,
  freeze it, and train only the alignment side on top.

The retrieval head is a side branch, never spliced back into the main stack, so the base
model's generative path is byte-identical to the frozen checkpoint — alignment at zero
generative cost by construction.

---

## Results

Full fine-tuning, measured at each model's own alignment layer. Retrieval is R@1 (EN→TR),
perplexity is held-out Turkish Wikipedia.

| | Base | CPT | Final (L28) | Middle (L14) | Peak (L18) |
|---|---|---|---|---|---|
| TR PPL ↓ | 8.52 | **8.46** | 9.61 | 9.02 | 9.13 |
| EXAMS-TR | **0.471** | 0.448 | 0.422 | 0.344 | 0.428 |
| Tatoeba R@1 | 0.001 | 0.004 | **0.747** | 0.192 | 0.374 |
| FLORES xSIM++ | 0.017 | 0.012 | **0.949** | 0.640 | 0.922 |

LoRA-scoped alignment on the frozen CPT model reaches far lower retrieval
(Tatoeba 0.215 / 0.298 / 0.002 at L14 / L18 / L28), for two reasons visible in the
configuration: it has no language-modelling anchor, and it inherited a full-fine-tuning
learning rate (1e-5) rather than one appropriate for LoRA.

### Why these runs are preliminary

Zero-shot XNLI on the same checkpoints:

| | Base | CPT | Final (L28) | Middle (L14) | Peak (L18) |
|---|---|---|---|---|---|
| XNLI-TR | 0.337 | 0.351 | 0.354 | 0.359 | 0.390 |

The task is balanced over three classes, so chance is 0.333. Every checkpoint assigns a
single label to 71–99% of the 5,010 test items and effectively never predicts *neutral*
(2–67 predictions out of 5,010). These scores measure how complete the label collapse is,
not inferential ability — there is no downstream NLI signal here to damage, and therefore
no way to measure what alignment costs.

The main line of the thesis therefore uses Qwen2.5-1.5B-Instruct, which performs the task
at 0.598 calibrated accuracy with a balanced prediction distribution.

---

## Evaluation scripts

| Script | Measures |
|---|---|
| `evaluation/eval_baseline_instruct.py` | Retrieval, zero-shot NLI, Turkish perplexity, FLORES xSIM++, supervised NLI linear probe |
| `evaluation/eval_perplexity.py` | Held-out Turkish Wikipedia perplexity |
| `evaluation/exams.py` | EXAMS-TR multiple choice |
| `evaluation/layer_profile.py` | Per-layer retrieval and margin profile |
| `evaluation/eval_lora_align.py`, `eval_head.py` | Retrieval for the LoRA and side-branch regimes |
| `evaluation/nli_probe.py` | Supervised linear probe on frozen representations |

Note that `eval_baseline_instruct.py` scores retrieval with **raw cosine, one direction
only** (EN→TR), whereas `layer_profile.py` and the main line use **ratio-based margin,
both directions**. The two are not interchangeable; the tables above come from the former.
