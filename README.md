# Align Where Meaning Lives
### Layer Selection and Saturation-Aware Scheduling for English–Turkish Transfer in Decoder-Only LLMs

MSc thesis code — improving an LLM for a low-resource language (Turkish).

Cross-lingual alignment training makes a model far better at matching a sentence to its
translation, but it changes the same weights the model uses to generate text. This
repository contains two lines of experiments asking how much of that trade-off is
unavoidable: where in the network alignment should happen, and whether the cost to the
model's existing abilities can be reduced without giving up the alignment gain.

> **Research code.** Paths, SLURM partitions and account names are fixed for the cluster
> this ran on (LRZ AI Systems). It will not run unmodified elsewhere. It is published so
> the method and the results can be inspected, not as a package.

---

## Repository layout

| | |
|---|---|
| [`midalign-qwen25/`](midalign-qwen25/) | **Main line.** A fork of [MidAlign](https://github.com/dannigt/mid-align) reproduced on Turkish with Qwen2.5-1.5B-Instruct, plus four extensions developed for this thesis. Start at [`CONTRIBUTIONS.md`](midalign-qwen25/CONTRIBUTIONS.md). |
| [`preliminary-qwen3/`](preliminary-qwen3/) | **Preliminary line.** Continued pretraining and alternating LM/contrastive alignment on Qwen3-1.7B, written from scratch. Also holds the data-preparation and layer-profiling scripts both lines use. |
| `papers/` | Thesis proposal. |

Data, model checkpoints and raw logs are not in git. The pipelines that rebuild them are
documented in [`midalign-qwen25/CONTRIBUTIONS.md`](midalign-qwen25/CONTRIBUTIONS.md).

---

## What was added to MidAlign

Upstream ends at commit `c3fa8ef`; everything after it is this thesis:

```bash
cd midalign-qwen25 && git log --oneline c3fa8ef..HEAD
```

- **Layer selection by measurement.** The alignment layer is profiled on the untrained
  base model rather than assumed to be the middle one. For Qwen2.5-1.5B-Instruct this
  selects layer 21, not the geometric middle (14).
- **SAAS — saturation-aware alignment scheduling.** Separate optimiser states for the two
  objectives, with the alignment learning rate driven by in-batch retrieval accuracy
  instead of the schedule shared with language modelling. Alignment steps whose gradient
  is exactly zero are skipped rather than taken.
- **Bidirectional hard-negative margin loss**, replacing InfoNCE. A pair already separated
  from its hardest negative by the margin contributes exactly zero gradient — which is
  what makes saturation detectable in the first place.
- **Retention KL** against the frozen base model, applied on language-modelling steps only.

Each is opt-in; with no new flags, training reproduces upstream MidAlign exactly.

---

## Headline result

Alignment at layer 21, Qwen2.5-1.5B-Instruct. FLORES and Tatoeba are retrieval R@1
(higher is better), PPL is held-out Turkish Wikipedia (lower is better), EXAMS and XNLI
are contextually calibrated zero-shot accuracy.

| | FLORES | Tatoeba | PPL ↓ | EXAMS | XNLI |
|---|---|---|---|---|---|
| Base (no alignment) | 0.343 | 0.116 | **12.71** | **0.380** | **0.598** |
| MidAlign (alternating) | 0.992 | 0.912 | 14.89 | 0.362 | 0.438 |
| SAAS + margin loss | **0.996** | **0.954** | **13.12** | **0.375** | 0.407 |

Alignment works: retrieval goes from near-zero to ceiling. It is not free: perplexity and
zero-shot classification both degrade. The extensions recover much of the perplexity cost
(14.89 → 13.12) at better retrieval, but no configuration we tried recovers the XNLI loss —
a dissociation examined in the thesis.

Two methodological findings behind that table: multiple-choice scores must be
**contextually calibrated**, since the uncalibrated ranking is dominated by a per-letter
prior present even in the base model, and retrieval must be scored with **ratio-based
margin** rather than raw cosine, since pooled LLM representations are strongly affected by
hubness.

Full results are committed as JSON under `midalign-qwen25/results/`.

---

## Attribution

`midalign-qwen25/` is a derivative of [dannigt/mid-align](https://github.com/dannigt/mid-align),
which carries no licence file; it is published here with attribution for research
transparency. Please cite the original method as:

> Liu & Niehues (2025). *Middle-Layer Representation Alignment for Cross-Lingual Transfer
> in Fine-Tuned LLMs.* arXiv:2502.14830

Data sources: CCMatrix / NLLB (Schwenk et al., 2021; NLLB Team, 2022), Cosmos Turkish
Corpus v1.0 (COSMOS AI Research Group, Yıldız Technical University), FLORES-200, Tatoeba,
XNLI, EXAMS-TR.
