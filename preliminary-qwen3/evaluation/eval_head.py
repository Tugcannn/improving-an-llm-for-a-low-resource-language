"""
eval_head.py
============
Retrieval evaluation of a trained head (see train/train_head.py): loads the
FROZEN base model plus the head's state_dict, feeds each sentence through the
base up to (not including) head_source_layer -- captured via the same
forward_pre_hook + early-exit trick used in training, so the head sees exactly
what it was trained on -- then through the head, and pools+normalizes for
retrieval.

Two tasks (mirrors eval_baseline.py's Task 1 / Task 4 metrics exactly, so
numbers are directly comparable to the frozen base / full-model runs):
    1. Tatoeba EN-TR      -> plain cosine similarity, bidirectional R@1.
    2. FLORES-200 EN-TR   -> LASER-margin xSIM++, bidirectional.

Generative quality is NOT re-measured here: the head is a side branch (never
spliced into the main stack), so the base's causal-LM output is byte-identical
to the frozen checkpoint's own perplexity/NLI/exams results -- already on disk
for that checkpoint.

Usage:
    python eval_head.py --head_dir ../models/qwen3-1.7b-retrieval-head-l18 \
        --data_dir ../data/datasets --output_dir ../results/head_eval
"""

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--head_dir", type=str, required=True,
                     help="dir containing head.pt + head_config.json, from train_head.py")
parser.add_argument("--model", type=str, default=None,
                     help="override base model path; default = head_config.json's base_model")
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
# LOAD HEAD CONFIG + FROZEN BASE + HEAD
# ─────────────────────────────────────────────
head_dir = Path(args.head_dir)
with open(head_dir / "head_config.json") as f:
    head_config = json.load(f)

model_path = args.model or head_config["base_model"]
head_source_layer = head_config["head_source_layer"]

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

base_layer = model.model.layers[head_source_layer]
head = copy.deepcopy(base_layer).to(device)
head.load_state_dict(torch.load(head_dir / "head.pt", map_location=device))
head.eval()
log(f"Loaded head from {head_dir} -- head_source_layer={head_source_layer} "
    f"(hidden_states[{head_source_layer}] -> head -> retrieval embedding)")


# ─────────────────────────────────────────────
# FROZEN-BASE + HEAD FORWARD (early-exit hook, identical to train_head.py)
# ─────────────────────────────────────────────
class StopForward(Exception):
    pass


class LayerInputCapture:
    def __init__(self, layer):
        self.captured = None
        self.handle = layer.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args_, kwargs):
        hidden_states = args_[0] if args_ else kwargs["hidden_states"]
        self.captured = {
            "hidden_states": hidden_states,
            "attention_mask": kwargs.get("attention_mask"),
            "position_ids": kwargs.get("position_ids"),
            "position_embeddings": kwargs.get("position_embeddings"),
        }
        raise StopForward()

    def remove(self):
        self.handle.remove()


capture = LayerInputCapture(base_layer)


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
        except StopForward:
            pass
        c = capture.captured

        head_out = head(
            c["hidden_states"], attention_mask=c["attention_mask"],
            position_ids=c["position_ids"], position_embeddings=c["position_embeddings"],
            use_cache=False,
        )
        pooled = masked_mean_pool(head_out, encoded["attention_mask"])
        normalized = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        all_embs.append(normalized.cpu().numpy())

        if (start // args.batch_size) % 10 == 0:
            log(f"  Encoded {min(start + args.batch_size, len(sentences))}/{len(sentences)}")
    return np.vstack(all_embs)


results = {"head_dir": str(head_dir), "base_model": model_path,
           "head_source_layer": head_source_layer, "tasks": {}}

# ─────────────────────────────────────────────
# TASK 1 -- TATOEBA EN-TR  (plain cosine, bidirectional R@1)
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

log(f"\n  Sample EN -> TR retrievals (top-3):")
for i in range(min(args.n_show, n)):
    top3 = np.argsort(sim_matrix[i])[::-1][:3]
    hit = "OK" if top3[0] == i else "MISS"
    log(f"  [{hit}] EN query : {en_sentences[i].strip()[:70]}")
    log(f"        True TR  : {tr_sentences[i].strip()[:70]}")

log(f"\n  R@1(en->tr): {r_en2tr:.4f}  R@1(tr->en): {r_tr2en:.4f}  R@1(avg): {r_at_1:.4f}")

results["tasks"]["tatoeba_retrieval"] = {
    "dataset": "Tatoeba EN-TR", "n_pairs": n,
    "R@1_en2tr": round(r_en2tr, 4), "R@1_tr2en": round(r_tr2en, 4), "R@1_avg": round(r_at_1, 4),
}

# ─────────────────────────────────────────────
# TASK 2 -- FLORES-200 xSIM++  (LASER margin, bidirectional)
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

# ─────────────────────────────────────────────
# SAVE (results JSON + raw embeddings, for downstream diagnostics --
# e.g. diagnose_collapse.py -- to reuse without re-encoding)
# ─────────────────────────────────────────────
head_slug = head_dir.name
out_path = OUT / f"{head_slug}_eval.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

emb_path = OUT / f"{head_slug}_embeddings.npz"
np.savez(emb_path, tatoeba_emb_en=emb_en, tatoeba_emb_tr=emb_tr,
         flores_emb_en=emb_flores_en, flores_emb_tr=emb_flores_tr)
log(f"  Saved embeddings -> {emb_path}")

print(f"""
  Head:              {head_dir}
  Base (frozen):      {model_path}
  Tatoeba R@1 (avg):  {r_at_1:.4f}
  FLORES xSIM++ (avg): {xsim_pp:.4f}
  Saved -> {out_path}

  NOTE: generative quality (perplexity/NLI/exams) is NOT re-measured -- the
  head is a side branch, never spliced into the main stack, so the base's
  causal-LM output is byte-identical to the frozen checkpoint's own results
  already on disk (results/eval/*qwen3-1.7b-tr-cpt*).
""", flush=True)
