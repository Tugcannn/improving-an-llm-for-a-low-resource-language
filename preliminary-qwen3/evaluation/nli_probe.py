"""
nli_probe.py
============
Supervised linear-probe NLI (XNLI Turkish) on frozen sentence embeddings.

Bu, eval_baseline.py'daki zero-shot generative NLI'nin ALTERNATIFI (yerine geçmez):
harf-prior biasını tamamen eleyip "temsilde entailment bilgisi doğrusal olarak
okunabiliyor mu?" sorusunu ölçer.

Yöntem (InferSent/SBERT-NLI reçetesi):
  1. premise -> u, hypothesis -> v   (masked mean-pool, eval_baseline ile birebir)
  2. özellik: [u, v, |u-v|, u*v]
  3. XNLI-tr train'de LogisticRegression eğit, test'te ölç.

Kullanım:
    python nli_probe.py --model <path/id> [--train_n 40000]
"""

import argparse, json, os
from pathlib import Path
import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--model",      type=str, required=True)
parser.add_argument("--data_dir",   type=str, default="../data/datasets")
parser.add_argument("--output_dir", type=str, default="../results/nli_probe")
parser.add_argument("--train_n",    type=int, default=40000)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--max_length", type=int, default=128)
parser.add_argument("--layer",      type=int, default=-1,
                    help="hidden_states index to pool (default -1 = son katman, eval ile aynı)")
parser.add_argument("--seed",       type=int, default=42)
args = parser.parse_args()

LABEL_MAP = {0: "entailment", 1: "neutral", 2: "contradiction"}


def log(msg):
    print(f"  {msg}", flush=True)


def banner(t):
    print(f"\n{'-'*60}\n  {t}\n{'-'*60}", flush=True)


banner(f"Loading model: {args.model}")
tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="auto",
    trust_remote_code=True, attn_implementation="eager",
)
model.eval()
log(f"Device: {next(model.parameters()).device}")


@torch.no_grad()
def get_embedding(texts):
    enc = tokenizer(texts, padding=True, truncation=True,
                    max_length=args.max_length, return_tensors="pt").to(model.device)
    out = model(**enc, output_hidden_states=True)
    hidden = out.hidden_states[args.layer]
    mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    emb = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
    emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)   # L2 norm (probe stabilitesi)
    return emb.cpu().numpy()


def encode_all(sentences, tag):
    out = []
    for i in range(0, len(sentences), args.batch_size):
        out.append(get_embedding(sentences[i:i + args.batch_size]))
        if (i // args.batch_size) % 50 == 0:
            log(f"  [{tag}] {min(i + args.batch_size, len(sentences))}/{len(sentences)}")
    return np.vstack(out)


def features(u, v):
    return np.concatenate([u, v, np.abs(u - v), u * v], axis=1)


DATA = Path(args.data_dir)
ds = load_from_disk(str(DATA / "xnli_tr"))

train = ds["train"].shuffle(seed=args.seed).select(range(min(args.train_n, len(ds["train"]))))
test = ds["test"]
log(f"train_n={len(train)}  test_n={len(test)}")

banner("Encoding TRAIN")
Xtr = features(encode_all(train["premise"], "tr-prem"),
               encode_all(train["hypothesis"], "tr-hyp"))
ytr = np.array(train["label"])

banner("Encoding TEST")
Xte = features(encode_all(test["premise"], "te-prem"),
               encode_all(test["hypothesis"], "te-hyp"))
yte = np.array(test["label"])

banner("Training linear probe (LogisticRegression)")
scaler = StandardScaler().fit(Xtr)
clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
clf.fit(scaler.transform(Xtr), ytr)

pred = clf.predict(scaler.transform(Xte))
acc = accuracy_score(yte, pred)
macro_f1 = f1_score(yte, pred, average="macro")
cm = confusion_matrix(yte, pred, labels=[0, 1, 2])
pred_dist = {LABEL_MAP[k]: int((pred == k).sum()) for k in [0, 1, 2]}

banner("RESULTS")
log(f"Model: {args.model}")
log(f"Probe NLI accuracy: {acc:.4f}   (chance=0.333)")
log(f"Macro-F1:           {macro_f1:.4f}")
log(f"Pred distribution:  {pred_dist}")
log("Confusion matrix (rows=true ent/neu/con, cols=pred):")
for r, name in zip(cm, ["ent", "neu", "con"]):
    log(f"    {name}: {r.tolist()}")

os.makedirs(args.output_dir, exist_ok=True)
safe = args.model.replace("/", "_")
outp = Path(args.output_dir) / f"{safe}_nli_probe.json"
json.dump({
    "model": args.model,
    "method": "linear-probe [u,v,|u-v|,u*v] on masked-mean-pool embeddings",
    "layer": args.layer, "train_n": len(train), "test_n": len(test),
    "accuracy": round(float(acc), 4),
    "macro_f1": round(float(macro_f1), 4),
    "pred_distribution": pred_dist,
    "confusion_matrix": cm.tolist(),
}, open(outp, "w"), ensure_ascii=False, indent=2)
log(f"Saved -> {outp}")
