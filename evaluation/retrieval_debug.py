"""
retrieval_debug.py
==================
Sadece Task 1 (Tatoeba EN-TR cross-lingual retrieval). eval_baseline.py'daki
Task 1 mantığının birebir aynısı; fark: tüm pair'ler için top-3'ü bastırır
ve hub (over-retrieved) cümle analizi ekler.

Kullanım:
    python retrieval_debug.py --model mistralai/Mistral-7B-v0.1
"""

import argparse
import torch
import numpy as np
from pathlib import Path
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--model",      type=str, required=True)
parser.add_argument("--data_dir",   type=str, default="../data/datasets")
parser.add_argument("--tatoeba_n",  type=int, default=1000)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--max_length", type=int, default=256)
parser.add_argument("--device",     type=str, default="auto")
args = parser.parse_args()


def banner(title):
    print(f"\n{'-'*60}\n  {title}\n{'-'*60}", flush=True)


def log(msg):
    print(f"  {msg}", flush=True)


banner(f"Loading model: {args.model}")
tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    args.model,
    dtype=torch.bfloat16,
    device_map=args.device,
    trust_remote_code=True,
    attn_implementation="eager",
)
model.eval()
log(f"Loaded -- layers: {model.config.num_hidden_layers}")
log(f"Device: {next(model.parameters()).device}")


banner("Task 1/1  Cross-Lingual Retrieval  (Tatoeba EN-TR)")

DATA = Path(args.data_dir)
ds_tatoeba = load_from_disk(str(DATA / "tatoeba_en_tr"))["test"]
if args.tatoeba_n < len(ds_tatoeba):
    ds_tatoeba = ds_tatoeba.select(range(args.tatoeba_n))

log(f"Pairs: {len(ds_tatoeba)}")
tr_sentences = ds_tatoeba["sentence1"]
en_sentences = ds_tatoeba["sentence2"]


def get_embedding(texts):
    encoded = tokenizer(
        texts, padding=True, truncation=True,
        max_length=args.max_length, return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        out = model(**encoded, output_hidden_states=True)
    mask   = encoded["attention_mask"].unsqueeze(-1).float()
    hidden = out.hidden_states[-1]
    emb    = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
    return emb.cpu().float().numpy()


def encode_all(sentences):
    all_embs = []
    for i in range(0, len(sentences), args.batch_size):
        batch = sentences[i : i + args.batch_size]
        all_embs.append(get_embedding(batch))
        if (i // args.batch_size) % 10 == 0:
            log(f"  Encoded {min(i + args.batch_size, len(sentences))}/{len(sentences)}")
    return np.vstack(all_embs)


def cosine_sim_matrix(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a @ b.T


log("Encoding Turkish sentences...")
emb_tr = encode_all(tr_sentences)
log("Encoding English sentences...")
emb_en = encode_all(en_sentences)
log("Computing similarity matrix...")
sim_matrix = cosine_sim_matrix(emb_en, emb_tr)

N = len(en_sentences)

# Tüm pair'ler için top-3
log(f"\n  EN -> TR retrievals (all {N} queries, top-3):")
for i in range(N):
    top3 = np.argsort(sim_matrix[i])[::-1][:3]
    hit  = "OK" if top3[0] == i else "MISS"
    log(f"  [{i:4d}] [{hit}] EN query : {en_sentences[i].strip()[:70]}")
    log(f"              True TR  : {tr_sentences[i].strip()[:70]}")
    for rank, j in enumerate(top3):
        marker = " <-- CORRECT" if j == i else ""
        log(f"              Rank {rank+1} (sim={sim_matrix[i][j]:.3f}): {tr_sentences[j].strip()[:70]}{marker}")
    log("")

# Similarity stats
diag_sims = np.array([sim_matrix[i, i] for i in range(N)])
off_sims  = sim_matrix[~np.eye(N, dtype=bool)]
log(f"  Similarity stats -- correct pairs: mean={diag_sims.mean():.3f}  std={diag_sims.std():.3f}")
log(f"  Similarity stats -- random pairs:  mean={off_sims.mean():.3f}  std={off_sims.std():.3f}")
log(f"  Margin (correct - random mean): {diag_sims.mean() - off_sims.mean():.4f}")

correct_count = sum(1 for i in range(N) if np.argmax(sim_matrix[i]) == i)
r_at_1 = correct_count / N
log(f"\n  R@1: {r_at_1:.4f}  ({correct_count}/{N})")

# Hub analysis: hangi TR cümleleri rank-1 olarak aşırı sıklıkta seçildi?
banner("Hub analysis  (over-retrieved TR sentences)")
top1_targets = np.argmax(sim_matrix, axis=1)
unique, counts = np.unique(top1_targets, return_counts=True)
hubs = sorted(zip(counts, unique), reverse=True)[:20]
log(f"Top-20 TR sentences chosen as rank-1 across all EN queries:")
for c, j in hubs:
    log(f"  {c:4d}x  [idx={j}]  {tr_sentences[j].strip()[:70]}")
