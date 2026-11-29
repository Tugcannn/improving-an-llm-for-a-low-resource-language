"""
diagnose_collapse.py
=====================
Embedding-geometry diagnostics (Wang & Isola 2020 alignment/uniformity) to
test whether a retrieval head/LoRA adapter has collapsed: for a collapsed
representation, random NON-matching pairs (uniformity) become nearly as
similar as TRUE parallel pairs (alignment) -- the gap between the two closes
toward 0. A healthy model shows high alignment (true pairs very similar) and
low/moderate uniformity (random pairs spread out, not bunched together).

    Uniformity: mean+std cosine sim of ~5000 random TR-TR NON-matching pairs.
                Side is fixed to TR-TR for every model so numbers are
                comparable across checkpoints.
    Alignment:  mean+std cosine sim of the TRUE EN-TR parallel pairs
                (diagonal of the Tatoeba embedding arrays).

Does NOT load any model or re-encode anything: it reuses the exact Tatoeba
embeddings eval_head.py / eval_lora_align.py already computed and saved
(*_embeddings.npz), and pulls Tatoeba R@1 / FLORES xSIM++ from the matching
*_eval.json those scripts also wrote. Guarantees the diagnostic and the
retrieval numbers come from the identical embedding set, and costs no GPU time.

Appends one row per run to a shared CSV and reprints the whole table.

Usage:
    python diagnose_collapse.py --model_name head-L18 --eval_dir ../results/head_eval --slug qwen3-1.7b-retrieval-head-l18
    python diagnose_collapse.py --model_name LoRA-L18 --eval_dir ../results/head_eval --slug qwen3-1.7b-lora-align-l18
    python diagnose_collapse.py --model_name LoRA-L28 --eval_dir ../results/head_eval --slug qwen3-1.7b-lora-align-l28
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, required=True, help="label for the output row, e.g. 'head-L18'")
parser.add_argument("--eval_dir", type=str, default=str(Path.home() / "project/results/head_eval"),
                     help="dir containing <slug>_embeddings.npz and <slug>_eval.json from eval_head.py / eval_lora_align.py")
parser.add_argument("--slug", type=str, required=True,
                     help="checkpoint dir name used by eval_head.py/eval_lora_align.py, "
                          "e.g. 'qwen3-1.7b-retrieval-head-l18'")
parser.add_argument("--output_csv", type=str,
                     default=str(Path.home() / "project/results/head_eval/collapse_diagnostics.csv"))
parser.add_argument("--n_uniformity_pairs", type=int, default=5000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()


def banner(title):
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}", flush=True)


def log(msg):
    print(f"  {msg}", flush=True)


eval_dir = Path(args.eval_dir)
emb_path = eval_dir / f"{args.slug}_embeddings.npz"
eval_json_path = eval_dir / f"{args.slug}_eval.json"

banner(f"Loading saved embeddings: {emb_path}")
data = np.load(emb_path)
emb_en, emb_tr = data["tatoeba_emb_en"], data["tatoeba_emb_tr"]
n = len(emb_en)
log(f"Tatoeba pairs: {n}  (reused as-is from eval_head.py/eval_lora_align.py, no re-encoding)")

# ─────────────────────────────────────────────
# UNIFORMITY -- ~5000 random NON-matching TR-TR pairs (side fixed for
# comparability across all models diagnosed with this script)
# ─────────────────────────────────────────────
banner("Uniformity  (random non-matching TR-TR pairs)")
rng = np.random.default_rng(args.seed)
i_idx = rng.integers(0, n, size=args.n_uniformity_pairs * 2)
j_idx = rng.integers(0, n, size=args.n_uniformity_pairs * 2)
keep = i_idx != j_idx
i_idx, j_idx = i_idx[keep][: args.n_uniformity_pairs], j_idx[keep][: args.n_uniformity_pairs]
uniformity_sims = np.sum(emb_tr[i_idx] * emb_tr[j_idx], axis=1)  # already L2-normalized -> dot == cosine
uniformity_mean, uniformity_std = float(uniformity_sims.mean()), float(uniformity_sims.std())
log(f"n_pairs={len(i_idx)}  mean={uniformity_mean:.4f}  std={uniformity_std:.4f}")

# ─────────────────────────────────────────────
# ALIGNMENT -- true EN-TR parallel pairs (diagonal)
# ─────────────────────────────────────────────
banner("Alignment  (true EN-TR parallel pairs)")
alignment_sims = np.sum(emb_en * emb_tr, axis=1)
alignment_mean, alignment_std = float(alignment_sims.mean()), float(alignment_sims.std())
log(f"n_pairs={n}  mean={alignment_mean:.4f}  std={alignment_std:.4f}")

gap = alignment_mean - uniformity_mean
log(f"\n  Alignment - Uniformity gap: {gap:.4f}  "
    f"(near 0 => geometric collapse; large positive => healthy separation)")

# ─────────────────────────────────────────────
# PULL EXISTING RETRIEVAL METRICS
# ─────────────────────────────────────────────
tatoeba_r1, flores_xsim = None, None
if eval_json_path.exists():
    with open(eval_json_path) as f:
        prev = json.load(f)
    tatoeba_r1 = prev.get("tasks", {}).get("tatoeba_retrieval", {}).get("R@1_avg")
    flores_xsim = prev.get("tasks", {}).get("flores_xsim", {}).get("xSIM++")
else:
    log(f"  WARNING: {eval_json_path} not found -- tatoeba_r1/flores_xsim left blank")

# ─────────────────────────────────────────────
# APPEND TO SHARED CSV + PRINT FULL TABLE
# ─────────────────────────────────────────────
out_csv = Path(args.output_csv)
out_csv.parent.mkdir(parents=True, exist_ok=True)
fieldnames = ["model", "uniformity_mean", "uniformity_std", "alignment_mean", "alignment_std",
              "align_minus_uniform_gap", "tatoeba_r1", "flores_xsim"]
row = {
    "model": args.model_name,
    "uniformity_mean": round(uniformity_mean, 4),
    "uniformity_std": round(uniformity_std, 4),
    "alignment_mean": round(alignment_mean, 4),
    "alignment_std": round(alignment_std, 4),
    "align_minus_uniform_gap": round(gap, 4),
    "tatoeba_r1": tatoeba_r1,
    "flores_xsim": flores_xsim,
}

existing_rows = []
if out_csv.exists():
    with open(out_csv, newline="") as f:
        existing_rows = [r for r in csv.DictReader(f) if r["model"] != args.model_name]
existing_rows.append({k: str(v) for k, v in row.items()})

with open(out_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(existing_rows)

banner("COLLAPSE DIAGNOSTICS TABLE")
header = f"{'model':<12} {'unif_mean':>10} {'unif_std':>9} {'align_mean':>11} {'align_std':>10} {'gap':>8} {'tatoeba_r1':>11} {'flores_xsim':>12}"
print(header)
print("-" * len(header))
for r in existing_rows:
    print(f"{r['model']:<12} {r['uniformity_mean']:>10} {r['uniformity_std']:>9} "
          f"{r['alignment_mean']:>11} {r['alignment_std']:>10} {r['align_minus_uniform_gap']:>8} "
          f"{r['tatoeba_r1']:>11} {r['flores_xsim']:>12}")

print(f"\n  Saved -> {out_csv}\n", flush=True)
