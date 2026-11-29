"""
eval_lora_align.py
===================
Retrieval evaluation of a LoRA-scoped alignment adapter (see
train/train_lora_align.py): loads the frozen base, re-injects LoRA into blocks
0..align_layer-1 exactly as at training time, loads the saved A/B matrices,
then encodes sentences up to hidden_states[align_layer] -- via the same
forward_hook + early-exit trick used in training -- pools, normalizes, and
runs the same two retrieval tasks as eval_head.py (so numbers are directly
comparable to the single-layer-head results):
    1. Tatoeba EN-TR      -> plain cosine similarity, bidirectional R@1.
    2. FLORES-200 EN-TR   -> LASER-margin xSIM++, bidirectional.

Generative quality is NOT re-measured here: LoRALinear.set_enabled(False) makes
every adapted module byte-identical to the frozen base, so a downstream
perplexity/NLI/exams run with adapters off would reproduce the frozen
checkpoint's own already-measured results exactly.

Usage:
    python eval_lora_align.py --lora_dir ../models/qwen3-1.7b-lora-align-l18 \
        --data_dir ../data/datasets --output_dir ../results/head_eval
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET_MODULES = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]

parser = argparse.ArgumentParser()
parser.add_argument("--lora_dir", type=str, required=True,
                     help="dir containing lora.pt + lora_config.json, from train_lora_align.py")
parser.add_argument("--model", type=str, default=None,
                     help="override base model path; default = lora_config.json's base_model")
parser.add_argument("--data_dir", type=str, default=str(Path.home() / "project/data/datasets"))
parser.add_argument("--output_dir", type=str, default=str(Path.home() / "project/results/head_eval"))
parser.add_argument("--tatoeba_n", type=int, default=1000)
parser.add_argument("--flores_n", type=int, default=1012)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--max_length", type=int, default=1024)
parser.add_argument("--k", type=int, default=4, help="kNN neighborhood size for xSIM++ margin scoring")
parser.add_argument("--n_show", type=int, default=5)
args = parser.parse_args()

OUT = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)


def banner(title):
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}", flush=True)


def log(msg):
    print(f"  {msg}", flush=True)


# ─────────────────────────────────────────────
# LoRA (must match train_lora_align.py exactly)
# ─────────────────────────────────────────────
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        device, dtype = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self._enabled = True

    def set_enabled(self, enabled: bool):
        self._enabled = enabled

    def forward(self, x):
        out = self.base(x)
        if self._enabled and self.r > 0:
            out = out + (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return out


def inject_lora(layer, r, alpha, dropout):
    injected = []
    for path in TARGET_MODULES:
        *parents, attr = path.split(".")
        parent = layer
        for p in parents:
            parent = getattr(parent, p)
        original = getattr(parent, attr)
        wrapped = LoRALinear(original, r, alpha, dropout)
        setattr(parent, attr, wrapped)
        injected.append((path, wrapped))
    return injected


# ─────────────────────────────────────────────
# LOAD CONFIG + FROZEN BASE + LoRA
# ─────────────────────────────────────────────
lora_dir = Path(args.lora_dir)
with open(lora_dir / "lora_config.json") as f:
    lora_config = json.load(f)

model_path = args.model or lora_config["base_model"]
align_layer = lora_config["align_layer"]

banner(f"Loading frozen base: {model_path}")
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_cache=False
).to(device)
model.config.use_cache = False
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

lora_modules = []
for i in range(align_layer):
    lora_modules.extend(inject_lora(
        model.model.layers[i], lora_config["lora_r"], lora_config["lora_alpha"], lora_config["lora_dropout"]
    ))

state = torch.load(lora_dir / "lora.pt", map_location=device)
for name, module in lora_modules:
    module.lora_A.data.copy_(state[name]["lora_A"].to(device))
    module.lora_B.data.copy_(state[name]["lora_B"].to(device))

# model.eval() ran BEFORE inject_lora, so the newly attached LoRALinear.dropout
# submodules default to training=True and never got switched -- dropout was
# staying ACTIVE at inference otherwise. Re-running .eval() now (after
# injection) recursively puts every submodule, including these, into eval mode.
model.eval()

log(f"Loaded LoRA from {lora_dir} -- align_layer={align_layer}, "
    f"{len(lora_modules)} modules, r={lora_config['lora_r']} alpha={lora_config['lora_alpha']}")


# ─────────────────────────────────────────────
# EARLY-EXIT CAPTURE (mirrors train_lora_align.py; no_grad here, eval-only)
# ─────────────────────────────────────────────
class CaptureAndStop(Exception):
    pass


class OutputCapture:
    def __init__(self, layer):
        self.captured = None
        self.handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.captured = output
        raise CaptureAndStop()

    def remove(self):
        self.handle.remove()


capture = OutputCapture(model.model.layers[align_layer - 1])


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
        encoded = tokenizer(
            batch, padding=True, truncation=True,
            max_length=args.max_length, return_tensors="pt",
        ).to(device)

        try:
            model.model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
                        use_cache=False, output_hidden_states=False)
        except CaptureAndStop:
            pass
        hidden = capture.captured

        pooled = masked_mean_pool(hidden, encoded["attention_mask"])
        normalized = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        all_embs.append(normalized.cpu().numpy())

        if (start // args.batch_size) % 10 == 0:
            log(f"  Encoded {min(start + args.batch_size, len(sentences))}/{len(sentences)}")
    return np.vstack(all_embs)


results = {"lora_dir": str(lora_dir), "base_model": model_path, "align_layer": align_layer, "tasks": {}}

# ─────────────────────────────────────────────
# TASK 1 -- TATOEBA EN-TR
# ─────────────────────────────────────────────
banner("Task 1/2  Cross-Lingual Retrieval  (Tatoeba EN-TR)")

ds_tatoeba = load_from_disk(str(Path(args.data_dir) / "tatoeba_en_tr"))["test"]
if args.tatoeba_n < len(ds_tatoeba):
    ds_tatoeba = ds_tatoeba.select(range(args.tatoeba_n))
tr_sentences = ds_tatoeba["sentence1"]
en_sentences = ds_tatoeba["sentence2"]
log(f"Pairs: {len(ds_tatoeba)}")

log("Encoding Turkish sentences...")
emb_tr = encode_all(tr_sentences)
log("Encoding English sentences...")
emb_en = encode_all(en_sentences)

sim_matrix = emb_en @ emb_tr.T
n = len(en_sentences)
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

log("Encoding English sentences...")
emb_flores_en = encode_all(flores_en_sents)
log("Encoding Turkish sentences...")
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

capture.remove()

lora_slug = lora_dir.name
out_path = OUT / f"{lora_slug}_eval.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

emb_path = OUT / f"{lora_slug}_embeddings.npz"
np.savez(emb_path, tatoeba_emb_en=emb_en, tatoeba_emb_tr=emb_tr,
         flores_emb_en=emb_flores_en, flores_emb_tr=emb_flores_tr)
log(f"  Saved embeddings -> {emb_path}")

print(f"""
  LoRA dir:            {lora_dir}
  Base (frozen):        {model_path}
  Tatoeba R@1 (avg):     {r_at_1:.4f}
  FLORES xSIM++ (avg):   {xsim_pp:.4f}
  Saved -> {out_path}
""", flush=True)
