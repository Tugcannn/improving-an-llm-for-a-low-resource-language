"""
layer_profile_tatoeba.py
=========================
Per-layer cross-lingual retrieval profiling of a (possibly fine-tuned) model
on the Tatoeba EN-TR eval set. For every hidden_states index 0..num_hidden_layers
(0 = embedding output) computes bidirectional retrieval R@1 via plain cosine
similarity -- same pooling/metric as Task 1 of eval_baseline.py, just swept
across all layers instead of a single --layer.

Usage:
    python layer_profile_tatoeba.py --model ../models/qwen3-1.7b-alternating-final \
        --data_dir ../data/datasets --output_dir ../results/layer_profile
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--data_dir", type=str,
                     default=str(Path.home() / "project/data/datasets"))
parser.add_argument("--output_dir", type=str,
                     default=str(Path.home() / "project/results/layer_profile"))
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--tatoeba_n", type=int, default=1000)
parser.add_argument("--max_length", type=int, default=1024)
parser.add_argument("--device", type=str, default="auto")
args = parser.parse_args()

OUT = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)


def banner(title):
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}", flush=True)


def log(msg):
    print(f"  {msg}", flush=True)


# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
banner(f"Loading model: {args.model}")

tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    args.model,
    dtype=torch.bfloat16,
    device_map=args.device,
    trust_remote_code=True,
    attn_implementation="eager",
)
model.eval()

num_layers = model.config.num_hidden_layers
log(f"Loaded -- num_hidden_layers: {num_layers}  (profiling hidden_states[0..{num_layers}], 0=embeddings)")
log(f"Device: {next(model.parameters()).device}")

# ─────────────────────────────────────────────
# LOAD TATOEBA EN-TR
# ─────────────────────────────────────────────
banner("Loading Tatoeba EN-TR")

ds = load_from_disk(str(Path(args.data_dir) / "tatoeba_en_tr"))["test"]
if args.tatoeba_n < len(ds):
    ds = ds.select(range(args.tatoeba_n))
tr_sentences = ds["sentence1"]
en_sentences = ds["sentence2"]
log(f"Pairs: {len(ds)}")


# ─────────────────────────────────────────────
# ENCODE ALL LAYERS (single forward pass per batch)
# ─────────────────────────────────────────────
def masked_mean_pool(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


@torch.no_grad()
def encode_all_layers(sentences):
    """Returns {layer_idx: (N, dim) np.float32}, L2-normalized, for layers 0..num_layers."""
    per_layer = {layer: [] for layer in range(0, num_layers + 1)}
    for start in range(0, len(sentences), args.batch_size):
        batch = sentences[start : start + args.batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True,
            max_length=args.max_length, return_tensors="pt",
        ).to(model.device)

        out = model(**encoded, output_hidden_states=True, use_cache=False)
        for layer in range(0, num_layers + 1):
            pooled = masked_mean_pool(out.hidden_states[layer], encoded["attention_mask"])
            normalized = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
            per_layer[layer].append(normalized.cpu().numpy())

        if (start // args.batch_size) % 10 == 0:
            log(f"  Encoded {min(start + args.batch_size, len(sentences))}/{len(sentences)}")

    return {layer: np.concatenate(chunks, axis=0) for layer, chunks in per_layer.items()}


banner("Encoding EN sentences (all layers, single forward pass per batch)")
en_by_layer = encode_all_layers(en_sentences)

banner("Encoding TR sentences (all layers, single forward pass per batch)")
tr_by_layer = encode_all_layers(tr_sentences)


# ─────────────────────────────────────────────
# PER-LAYER BIDIRECTIONAL R@1 (cosine, embeddings already L2-normalized)
# ─────────────────────────────────────────────
banner("Scoring layers")

rows = []
for layer in range(0, num_layers + 1):
    sim = en_by_layer[layer] @ tr_by_layer[layer].T  # (N, N), rows=EN, cols=TR
    n = sim.shape[0]
    r_en2tr = float(np.sum(np.argmax(sim, axis=1) == np.arange(n)) / n)
    r_tr2en = float(np.sum(np.argmax(sim, axis=0) == np.arange(n)) / n)
    r_at_1 = (r_en2tr + r_tr2en) / 2
    rows.append({"layer": layer, "r_at_1_en2tr": r_en2tr, "r_at_1_tr2en": r_tr2en, "r_at_1": r_at_1})
    log(f"  layer {layer:>2}/{num_layers}  R@1(en->tr)={r_en2tr:.4f}  R@1(tr->en)={r_tr2en:.4f}  R@1(avg)={r_at_1:.4f}")

# ─────────────────────────────────────────────
# SAVE CSV
# ─────────────────────────────────────────────
model_slug = args.model.rstrip("/").replace("/", "_")
csv_path = OUT / f"{model_slug}_tatoeba_layer_profile.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["layer", "r_at_1_en2tr", "r_at_1_tr2en", "r_at_1"])
    writer.writeheader()
    writer.writerows(rows)
log(f"\n  Saved CSV -> {csv_path}")

# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────
layers = [r["layer"] for r in rows]
r_at_1s = [r["r_at_1"] for r in rows]

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(layers, r_at_1s, color="tab:red", marker="s", label="Retrieval R@1 (bidirectional)")
ax.set_xlabel("hidden_states layer index (0 = embeddings)")
ax.set_ylabel("Retrieval R@1")
ax.set_xticks(layers)
ax.set_title(f"Tatoeba EN-TR layer profiling -- {args.model}\n(n={len(ds)} pairs)")
ax.legend(loc="lower right")
fig.tight_layout()

plot_path = OUT / f"{model_slug}_tatoeba_layer_profile.png"
fig.savefig(plot_path, dpi=150)
log(f"  Saved plot -> {plot_path}")

# ─────────────────────────────────────────────
# PEAK LAYER
# ─────────────────────────────────────────────
banner("PEAK LAYER")

peak = max(rows, key=lambda r: r["r_at_1"])
log(f"  Peak R@1: layer {peak['layer']} (R@1={peak['r_at_1']:.4f})")

print(f"""
  Model:    {args.model}
  Pairs:    {len(ds)}
  Layers:   0..{num_layers}
  Peak R@1: layer {peak['layer']} ({peak['r_at_1']:.4f})
  CSV:      {csv_path}
  Plot:     {plot_path}
""", flush=True)
