"""
eval_plain_layer.py
====================
Retrieval evaluation of a PLAIN full-model checkpoint (no head, no LoRA -- e.g.
qwen3-1.7b-parallel-alternating-l18/l28) at one specified hidden_states index.
Mirrors eval_head.py / eval_lora_align.py's two tasks exactly, so numbers are
directly comparable to the head-only / LoRA tables:
    1. Tatoeba EN-TR      -> plain cosine similarity, bidirectional R@1.
    2. FLORES-200 EN-TR   -> LASER-margin xSIM++, bidirectional.

No hook/early-exit machinery needed here (unlike eval_head.py/eval_lora_align.py):
since the whole model is trainable and unmodified, hidden_states[layer] is just
read directly off a standard output_hidden_states=True forward pass.

Usage:
    python eval_plain_layer.py --model ../models/qwen3-1.7b-parallel-alternating-l18 \
        --layer 18 --data_dir ../data/datasets --output_dir ../results/head_eval
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--layer", type=int, required=True, help="hidden_states index to pool from")
parser.add_argument("--data_dir", type=str, default=str(Path.home() / "project/data/datasets"))
parser.add_argument("--output_dir", type=str, default=str(Path.home() / "project/results/head_eval"))
parser.add_argument("--tatoeba_n", type=int, default=1000)
parser.add_argument("--flores_n", type=int, default=1012)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--max_length", type=int, default=1024)
parser.add_argument("--k", type=int, default=4, help="kNN neighborhood size for xSIM++ margin scoring")
args = parser.parse_args()

OUT = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)


def banner(title):
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}", flush=True)


def log(msg):
    print(f"  {msg}", flush=True)


device = "cuda" if torch.cuda.is_available() else "cpu"
banner(f"Loading model: {args.model}")
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(
    args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_cache=False
).to(device)
model.config.use_cache = False
model.eval()
log(f"layer={args.layer}  num_hidden_layers={model.config.num_hidden_layers}")


def masked_mean_pool(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


@torch.no_grad()
def encode_all(sentences):
    all_embs = []
    for start in range(0, len(sentences), args.batch_size):
        batch = sentences[start: start + args.batch_size]
        encoded = tokenizer(batch, padding=True, truncation=True,
                             max_length=args.max_length, return_tensors="pt").to(device)
        out = model(**encoded, output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states[args.layer]
        pooled = masked_mean_pool(hidden, encoded["attention_mask"])
        normalized = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        all_embs.append(normalized.cpu().numpy())
        if (start // args.batch_size) % 10 == 0:
            log(f"  Encoded {min(start + args.batch_size, len(sentences))}/{len(sentences)}")
    return np.vstack(all_embs)


results = {"model": args.model, "layer": args.layer, "tasks": {}}

# ─────────────────────────────────────────────
# TASK 1 -- TATOEBA EN-TR
# ─────────────────────────────────────────────
banner("Task 1/2  Cross-Lingual Retrieval  (Tatoeba EN-TR)")

ds_tatoeba = load_from_disk(str(Path(args.data_dir) / "tatoeba_en_tr"))["test"]
if args.tatoeba_n < len(ds_tatoeba):
    ds_tatoeba = ds_tatoeba.select(range(args.tatoeba_n))
tr_sentences = ds_tatoeba["sentence1"]
en_sentences = ds_tatoeba["sentence2"]
n = len(ds_tatoeba)
log(f"Pairs: {n}")

log("Encoding TR...")
emb_tr = encode_all(tr_sentences)
log("Encoding EN...")
emb_en = encode_all(en_sentences)

sim_matrix = emb_en @ emb_tr.T
r_en2tr = float(np.sum(np.argmax(sim_matrix, axis=1) == np.arange(n)) / n)
r_tr2en = float(np.sum(np.argmax(sim_matrix, axis=0) == np.arange(n)) / n)
r_at_1 = (r_en2tr + r_tr2en) / 2
log(f"\n  R@1(en->tr): {r_en2tr:.4f}  R@1(tr->en): {r_tr2en:.4f}  R@1(avg): {r_at_1:.4f}")

results["tasks"]["tatoeba_retrieval"] = {
    "dataset": "Tatoeba EN-TR", "n_pairs": n,
    "R@1_en2tr": round(r_en2tr, 4), "R@1_tr2en": round(r_tr2en, 4), "R@1_avg": round(r_at_1, 4),
}

# ─────────────────────────────────────────────
# TASK 2 -- FLORES-200 xSIM++
# ─────────────────────────────────────────────
banner("Task 2/2  FLORES-200 xSIM++  (EN-TR devtest)")

ds_flores = load_from_disk(str(Path(args.data_dir) / "flores_plus_en_tr"))
flores_en_sents = ds_flores["en"]["text"][:args.flores_n]
flores_tr_sents = ds_flores["tr"]["text"][:args.flores_n]
log(f"Pairs: {len(flores_en_sents)}")

log("Encoding EN...")
emb_flores_en = encode_all(flores_en_sents)
log("Encoding TR...")
emb_flores_tr = encode_all(flores_tr_sents)


def xsim_plus_plus(emb_src, emb_tgt, k):
    src = emb_src / (np.linalg.norm(emb_src, axis=1, keepdims=True) + 1e-9)
    tgt = emb_tgt / (np.linalg.norm(emb_tgt, axis=1, keepdims=True) + 1e-9)
    sim = src @ tgt.T
    knn_tgt_mean = np.partition(sim, -k, axis=1)[:, -k:].mean(axis=1)
    knn_src_mean = np.partition(sim, -k, axis=0)[-k:, :].mean(axis=0)
    margin = 2 * sim / (knn_tgt_mean[:, None] + knn_src_mean[None, :] + 1e-9)
    n_ = len(emb_src)
    fwd = np.sum(np.argmax(margin, axis=1) == np.arange(n_)) / n_
    bwd = np.sum(np.argmax(margin, axis=0) == np.arange(n_)) / n_
    return (fwd + bwd) / 2, fwd, bwd


xsim_pp, xsim_fwd, xsim_bwd = xsim_plus_plus(emb_flores_en, emb_flores_tr, args.k)
log(f"\n  xSIM++ (avg): {xsim_pp:.4f}  (EN->TR): {xsim_fwd:.4f}  (TR->EN): {xsim_bwd:.4f}")

results["tasks"]["flores_xsim"] = {
    "dataset": "FLORES-200 EN-TR devtest", "n_pairs": len(flores_en_sents),
    "xSIM++": round(xsim_pp, 4), "xSIM++_fwd": round(xsim_fwd, 4), "xSIM++_bwd": round(xsim_bwd, 4),
}

model_slug = Path(args.model).name
out_path = OUT / f"{model_slug}_layer{args.layer}_eval.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

emb_path = OUT / f"{model_slug}_layer{args.layer}_embeddings.npz"
np.savez(emb_path, tatoeba_emb_en=emb_en, tatoeba_emb_tr=emb_tr,
         flores_emb_en=emb_flores_en, flores_emb_tr=emb_flores_tr)

print(f"""
  Model:               {args.model}
  Layer:               {args.layer}
  Tatoeba R@1 (avg):    {r_at_1:.4f}
  FLORES xSIM++ (avg):  {xsim_pp:.4f}
  Saved -> {out_path}
  Saved embeddings -> {emb_path}
""", flush=True)
