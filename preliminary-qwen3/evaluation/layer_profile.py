"""
layer_profile.py
=================
Per-layer alignment profiling of the untrained base model (Ablation #5:
peak-layer selection). For every hidden_states index 1..num_hidden_layers
(index 0 = embedding output, skipped) computes two cross-lingual alignment
scores on the parallel validation set:

    1. Cosine margin -- mean of the LASER margin matrix diagonal (correct pairs).
    2. Retrieval R@1 -- bidirectional (EN->TR / TR->EN) margin-based retrieval
                         accuracy, averaged. Identical definition to xSIM++
                         in eval_baseline.py.

Both metrics come from the same margin matrix (LASER kNN margin scoring),
computed once per layer from a single forward pass's hidden_states.

Pooling/normalization matches train_alternating_middle.py exactly:
masked_mean_pool (attention-mask weighted mean, no LM head) + F.normalize(p=2).

Usage:
    python layer_profile.py --model Qwen/Qwen3-1.7B-Base \
        --data_dir ../data/datasets/nllb_align_en_tr_200k_2k_2k \
        --output_dir ../results/layer_profile
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

# ─────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B-Base",
                     help="Must be the untrained base checkpoint, not a fine-tuned model.")
parser.add_argument("--data_dir", type=str,
                     default=str(Path.home() / "project/data/datasets/nllb_align_en_tr_200k_2k_2k"))
parser.add_argument("--output_dir", type=str,
                     default=str(Path.home() / "project/results/layer_profile"))
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--n_pairs", type=int, default=2000, help="validation pairs to use (max 2000)")
parser.add_argument("--k", type=int, default=4, help="kNN neighborhood size for LASER margin scoring")
parser.add_argument("--device", type=str, default="auto")
args = parser.parse_args()

if "Base" not in args.model:
    print(f"  WARNING: --model '{args.model}' does not look like the untrained base "
          f"checkpoint (expected e.g. Qwen/Qwen3-1.7B-Base). Continuing anyway.")

OUT = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)


def banner(title):
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}", flush=True)


def log(msg):
    print(f"  {msg}", flush=True)


# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
banner(f"Loading base model: {args.model}")

tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
pad_id = tokenizer.pad_token_id
if pad_id is None:
    pad_id = tokenizer.eos_token_id
if pad_id is None:
    raise ValueError("Tokenizer must define pad_token_id or eos_token_id")

model = AutoModelForCausalLM.from_pretrained(
    args.model,
    dtype=torch.bfloat16,
    device_map=args.device,
    trust_remote_code=True,
    attn_implementation="eager",
)
model.eval()
decoder = model.model  # decoder only -- skip the LM head, matches training's decoder_forward

num_layers = model.config.num_hidden_layers
log(f"Loaded -- num_hidden_layers: {num_layers}  (profiling hidden_states[1..{num_layers}])")
log(f"Device: {next(model.parameters()).device}")

# ─────────────────────────────────────────────
# LOAD PARALLEL VALIDATION SET
# ─────────────────────────────────────────────
banner("Loading parallel validation set")

val_path = Path(args.data_dir) / "validation-00000.parquet"
ds = load_dataset("parquet", data_files=str(val_path))["train"]
if args.n_pairs < len(ds):
    ds = ds.select(range(args.n_pairs))
log(f"Pairs: {len(ds)}  ({val_path})")


# ─────────────────────────────────────────────
# POOLING (identical to train_alternating_middle.py)
# ─────────────────────────────────────────────
def masked_mean_pool(hidden_states, attention_mask):
    """Mean-pool only non-padding token representations."""
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


@torch.no_grad()
def encode_all_layers(id_column):
    """Single forward pass per batch; returns {layer_idx: (N, dim) np.float32}
    of masked-mean-pooled, L2-normalized embeddings for every layer 1..num_layers."""
    per_layer = {layer: [] for layer in range(1, num_layers + 1)}
    for start in range(0, len(id_column), args.batch_size):
        chunk = id_column[start : start + args.batch_size]
        seqs = [torch.as_tensor(row, dtype=torch.long) for row in chunk]
        input_ids = pad_sequence(seqs, batch_first=True, padding_value=pad_id).to(model.device)
        attention_mask = torch.zeros_like(input_ids)
        for i, tokens in enumerate(seqs):
            attention_mask[i, : tokens.numel()] = 1

        out = decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        for layer in range(1, num_layers + 1):
            pooled = masked_mean_pool(out.hidden_states[layer], attention_mask)
            normalized = F.normalize(pooled.float(), p=2, dim=-1)
            per_layer[layer].append(normalized.cpu().numpy())

        if (start // args.batch_size) % 10 == 0:
            log(f"  Encoded {min(start + args.batch_size, len(id_column))}/{len(id_column)}")

    return {layer: np.concatenate(chunks, axis=0) for layer, chunks in per_layer.items()}


# ─────────────────────────────────────────────
# LASER MARGIN SCORING (reused from eval_baseline.py's xsim_plus_plus)
# ─────────────────────────────────────────────
def margin_matrix(emb_src, emb_tgt, k):
    """LASER kNN margin matrix. Embeddings are already L2-normalized, but we
    renormalize defensively so this matches xsim_plus_plus exactly."""
    src = emb_src / (np.linalg.norm(emb_src, axis=1, keepdims=True) + 1e-9)
    tgt = emb_tgt / (np.linalg.norm(emb_tgt, axis=1, keepdims=True) + 1e-9)
    sim = src @ tgt.T
    knn_tgt_mean = np.partition(sim, -k, axis=1)[:, -k:].mean(axis=1)
    knn_src_mean = np.partition(sim, -k, axis=0)[-k:, :].mean(axis=0)
    margin = 2 * sim / (knn_tgt_mean[:, None] + knn_src_mean[None, :] + 1e-9)
    return margin


def layer_scores(margin):
    n = margin.shape[0]
    cosine_margin = float(np.diag(margin).mean())
    fwd = np.sum(np.argmax(margin, axis=1) == np.arange(n)) / n
    bwd = np.sum(np.argmax(margin, axis=0) == np.arange(n)) / n
    r_at_1 = float((fwd + bwd) / 2)
    return cosine_margin, r_at_1


# ─────────────────────────────────────────────
# ENCODE EN / TR (aligned by row index)
# ─────────────────────────────────────────────
banner("Encoding EN sentences (all layers, single forward pass per batch)")
en_by_layer = encode_all_layers(ds["en_input_ids"])

banner("Encoding TR sentences (all layers, single forward pass per batch)")
tr_by_layer = encode_all_layers(ds["tr_input_ids"])

# ─────────────────────────────────────────────
# PER-LAYER MARGIN / R@1
# ─────────────────────────────────────────────
banner("Scoring layers")

rows = []
for layer in range(1, num_layers + 1):
    margin = margin_matrix(en_by_layer[layer], tr_by_layer[layer], args.k)
    cosine_margin, r_at_1 = layer_scores(margin)
    rows.append({"layer": layer, "cosine_margin": cosine_margin, "r_at_1": r_at_1})
    log(f"  layer {layer:>2}/{num_layers}  cosine_margin={cosine_margin:.4f}  R@1={r_at_1:.4f}")

# ─────────────────────────────────────────────
# SAVE CSV
# ─────────────────────────────────────────────
model_slug = args.model.replace("/", "_")
csv_path = OUT / f"{model_slug}_layer_profile.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["layer", "cosine_margin", "r_at_1"])
    writer.writeheader()
    writer.writerows(rows)
log(f"\n  Saved CSV -> {csv_path}")

# ─────────────────────────────────────────────
# PLOT (twin axis)
# ─────────────────────────────────────────────
layers = [r["layer"] for r in rows]
margins = [r["cosine_margin"] for r in rows]
r_at_1s = [r["r_at_1"] for r in rows]

fig, ax1 = plt.subplots(figsize=(10, 6))
ax2 = ax1.twinx()

l1, = ax1.plot(layers, margins, color="tab:blue", marker="o", label="Cosine margin")
l2, = ax2.plot(layers, r_at_1s, color="tab:red", marker="s", label="Retrieval R@1")

ax1.set_xlabel("hidden_states layer index")
ax1.set_ylabel("Cosine margin (mean diagonal)", color="tab:blue")
ax2.set_ylabel("Retrieval R@1 (bidirectional)", color="tab:red")
ax1.tick_params(axis="y", labelcolor="tab:blue")
ax2.tick_params(axis="y", labelcolor="tab:red")
ax1.set_xticks(layers)
ax1.set_title(f"Layer profiling -- {args.model}\n(n={len(ds)} EN-TR pairs)")
ax1.legend(handles=[l1, l2], loc="lower right")
fig.tight_layout()

plot_path = OUT / f"{model_slug}_layer_profile.png"
fig.savefig(plot_path, dpi=150)
log(f"  Saved plot -> {plot_path}")

# ─────────────────────────────────────────────
# PEAK LAYERS
# ─────────────────────────────────────────────
banner("PEAK LAYERS")

peak_margin_layer = max(rows, key=lambda r: r["cosine_margin"])
peak_r1_layer = max(rows, key=lambda r: r["r_at_1"])

log(f"  Peak cosine margin: layer {peak_margin_layer['layer']} "
    f"(margin={peak_margin_layer['cosine_margin']:.4f})")
log(f"  Peak R@1:           layer {peak_r1_layer['layer']} "
    f"(R@1={peak_r1_layer['r_at_1']:.4f})")

if peak_margin_layer["layer"] != peak_r1_layer["layer"]:
    log(f"\n  NOTE: peak layers DISAGREE -- cosine margin peaks at layer "
        f"{peak_margin_layer['layer']}, R@1 peaks at layer {peak_r1_layer['layer']}.")
else:
    log(f"\n  Peak layers AGREE: layer {peak_margin_layer['layer']}.")

print(f"""
  Model:              {args.model}
  Pairs:              {len(ds)}
  Layers profiled:    1..{num_layers}
  Peak cosine margin: layer {peak_margin_layer['layer']} ({peak_margin_layer['cosine_margin']:.4f})
  Peak R@1:           layer {peak_r1_layer['layer']} ({peak_r1_layer['r_at_1']:.4f})
  CSV:                {csv_path}
  Plot:               {plot_path}
""", flush=True)
