"""
eval_retrieval.py
=================
Cross-lingual retrieval evaluation for a mid-align PEFT adapter (saved by
run_clm_lora.py). Loads the frozen base + PEFT adapter (LoRA on all layers),
encodes sentences at hidden_states[align_layer] (the layer where the
contrastive loss was applied during training), mean-pools + L2-normalizes,
then runs two retrieval tasks:

    1. Tatoeba EN-TR    -> plain cosine R@1 AND LASER-margin R@1 (both, bidirectional)
    2. FLORES-200 EN-TR -> cosine R@1 AND xSIM++ (LASER-margin) R@1 (both, bidirectional)

align_layer is read from the adapter dir name (...-l<N>) unless --align_layer
is given. Pooling/normalization matches training (masked mean pool + F.normalize).

Extensible: add new tasks by appending to TASKS / results["tasks"].

Usage:
    python scripts/eval_retrieval.py \
        --adapter_dir models/qwen25-1.5b-midalign-l21 \
        --data_dir ../project/data/datasets \
        --output_dir results/retrieval
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--adapter_dir", default=None, help="mid-align PEFT adapter dir; omit for BASE-only baseline")
ap.add_argument("--align_layer", type=int, default=None, help="default: parse from dir name ...-l<N>")
ap.add_argument("--base_model", default=None, help="default: adapter_config.json base_model_name_or_path")
ap.add_argument("--data_dir", default=str(Path.home() / "project/data/datasets"))
ap.add_argument("--output_dir", default=str(Path.home() / "mid-align/results/retrieval"))
ap.add_argument("--tatoeba_n", type=int, default=1000)
ap.add_argument("--flores_n", type=int, default=1012)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--max_length", type=int, default=1024)
ap.add_argument("--k", type=int, default=4, help="kNN neighborhood for LASER-margin scoring")
args = ap.parse_args()

OUT = Path(args.output_dir); OUT.mkdir(parents=True, exist_ok=True)
adapter_dir = Path(args.adapter_dir) if args.adapter_dir else None


def log(m): print(f"  {m}", flush=True)
def banner(t): print(f"\n{'-'*60}\n  {t}\n{'-'*60}", flush=True)


# ---- resolve align_layer, base model, output tag ----
align_layer = args.align_layer
if adapter_dir is not None:
    if align_layer is None:
        m = re.search(r"-l(\d+)", adapter_dir.name)
        if not m:
            raise ValueError(f"Cannot parse align_layer from '{adapter_dir.name}'; pass --align_layer")
        align_layer = int(m.group(1))
    with open(adapter_dir / "adapter_config.json") as f:
        base_model = args.base_model or json.load(f)["base_model_name_or_path"]
    name = adapter_dir.name
    banner(f"Loading {base_model} + adapter {name} (align_layer={align_layer})")
else:
    if args.base_model is None or align_layer is None:
        raise ValueError("BASE-only mode needs both --base_model and --align_layer")
    base_model = args.base_model
    name = f"base_{base_model.split('/')[-1]}_l{align_layer}"
    banner(f"Loading BASE ONLY {base_model} (align_layer={align_layer})")
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(base_model)

# Disable the fork's contrastive branch for plain encoding: only_train_language_modeling=True
# skips it everywhere; set every custom field so the vendored modeling never hits a missing attr.
config = AutoConfig.from_pretrained(base_model)
for _k, _v in {
    "only_train_language_modeling": True, "only_train_contrastive": False,
    "additional_loss_layer": align_layer, "contrastive_loss_temperature": 0.1,
    "contrastive_loss_weight": 1.0, "distance_function": "cosine",
    "contrastive_pooling_type": "mean", "unidirectional_contrastive_loss": False,
    "inject_Ws": False, "alignment_matrices_path": None, "apply_inverse": False,
}.items():
    setattr(config, _k, _v)

model = AutoModelForCausalLM.from_pretrained(
    base_model, config=config, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
).to(device)
if adapter_dir is not None:
    model = PeftModel.from_pretrained(model, str(adapter_dir))
model.eval()
model.config.use_cache = False


def masked_mean_pool(h, mask):
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp_min(1.0)


@torch.no_grad()
def encode(sentences):
    embs = []
    for s in range(0, len(sentences), args.batch_size):
        batch = sentences[s: s + args.batch_size]
        enc = tokenizer(batch, padding=True, truncation=True,
                        max_length=args.max_length, return_tensors="pt").to(device)
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                    output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states[align_layer]          # after `align_layer` decoder layers
        pooled = masked_mean_pool(hidden, enc["attention_mask"])
        embs.append(F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy())
    return np.vstack(embs)


def cosine_r1(emb_a, emb_b):
    sim = emb_a @ emb_b.T
    n = len(emb_a)
    fwd = float(np.sum(np.argmax(sim, 1) == np.arange(n)) / n)
    bwd = float(np.sum(np.argmax(sim, 0) == np.arange(n)) / n)
    return {"R@1_fwd": round(fwd, 4), "R@1_bwd": round(bwd, 4), "R@1_avg": round((fwd + bwd) / 2, 4)}


def margin_r1(emb_a, emb_b, k):
    a = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-9)
    b = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-9)
    sim = a @ b.T
    knn_b = np.partition(sim, -k, axis=1)[:, -k:].mean(1)
    knn_a = np.partition(sim, -k, axis=0)[-k:, :].mean(0)
    margin = 2 * sim / (knn_b[:, None] + knn_a[None, :] + 1e-9)
    n = len(emb_a)
    fwd = float(np.sum(np.argmax(margin, 1) == np.arange(n)) / n)
    bwd = float(np.sum(np.argmax(margin, 0) == np.arange(n)) / n)
    return {"R@1_fwd": round(fwd, 4), "R@1_bwd": round(bwd, 4), "R@1_avg": round((fwd + bwd) / 2, 4)}


results = {"name": name, "base_model": base_model, "align_layer": align_layer, "tasks": {}}

# ---- Task 1: Tatoeba EN-TR (cosine + margin) ----
banner("Task 1  Tatoeba EN-TR")
ds = load_from_disk(str(Path(args.data_dir) / "tatoeba_en_tr"))["test"]
if args.tatoeba_n < len(ds):
    ds = ds.select(range(args.tatoeba_n))
emb_tr = encode(ds["sentence1"])   # TR
emb_en = encode(ds["sentence2"])   # EN
results["tasks"]["tatoeba"] = {
    "n_pairs": len(ds),
    "cosine": cosine_r1(emb_en, emb_tr),
    "margin": margin_r1(emb_en, emb_tr, args.k),
}
log(f"Tatoeba  cosine R@1={results['tasks']['tatoeba']['cosine']['R@1_avg']}  "
    f"margin R@1={results['tasks']['tatoeba']['margin']['R@1_avg']}")

# ---- Task 2: FLORES-200 EN-TR (cosine + xSIM++ margin) ----
banner("Task 2  FLORES-200 EN-TR")
fl = load_from_disk(str(Path(args.data_dir) / "flores_plus_en_tr"))
en_s = fl["en"]["text"][:args.flores_n]
tr_s = fl["tr"]["text"][:args.flores_n]
emb_fen = encode(en_s)
emb_ftr = encode(tr_s)
results["tasks"]["flores"] = {
    "n_pairs": len(en_s),
    "cosine": cosine_r1(emb_fen, emb_ftr),
    "xsim++": margin_r1(emb_fen, emb_ftr, args.k),
}
log(f"FLORES   cosine R@1={results['tasks']['flores']['cosine']['R@1_avg']}  "
    f"xSIM++ R@1={results['tasks']['flores']['xsim++']['R@1_avg']}")

out_path = OUT / f"{name}_retrieval.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
banner("SUMMARY")
print(json.dumps(results["tasks"], indent=2))
log(f"Saved -> {out_path}")
