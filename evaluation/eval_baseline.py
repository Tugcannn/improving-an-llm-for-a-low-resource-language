"""
eval_baseline.py
================
Zero-shot evaluation of a model on 3 tasks for model selection.

Tasks:
    1. Cross-lingual retrieval  -> Tatoeba EN-TR  (R@1)
    2. Zero-shot NLI            -> XNLI Turkish   (Accuracy, log-likelihood scoring)
    3. Turkish perplexity       -> Turkish Wikipedia (held-out)
    4. FLORES-200 xSIM++        -> EN-TR devtest  (margin-based retrieval accuracy)
    5. Supervised NLI probe     -> XNLI Turkish   (LogisticRegression on frozen embeddings
                                                   + hypothesis-only artefact control)

Usage:
    python eval_baseline.py --model Qwen/Qwen3-8B-Base --data_dir ../data/datasets
    python eval_baseline.py --model mistralai/Mistral-7B-v0.1 --data_dir ../data/datasets
"""

import argparse
import json
import math
import torch
import numpy as np
from pathlib import Path
from collections import Counter
from datasets import load_from_disk, load_dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# ─────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model",      type=str, required=True)
parser.add_argument("--data_dir",   type=str, default="./datasets")
parser.add_argument("--output_dir", type=str, default="./results")
parser.add_argument("--tatoeba_n",  type=int, default=1000)
parser.add_argument("--xnli_n",     type=int, default=5010)
parser.add_argument("--wiki_n",     type=int, default=200)
parser.add_argument("--wiki_dataset", type=str, default="wiki_clean_heldout",
                    help="held-out Wikipedia eval set (under --data_dir) for Task 3. "
                         "'wiki_clean_heldout' = decontaminated against the training corpus "
                         "(see evaluation/measure_wiki_contamination.py) -- already held-out, "
                         "no further split needed. 'turkish_wikipedia' = legacy raw set; "
                         "kept for reproducing old (pre-decontamination) numbers, applies the "
                         "original 90/10 held-out split. Perplexity is NOT comparable across "
                         "the two -- different article pool, different truncation (see "
                         "--char_limit_guard).")
parser.add_argument("--flores_n",   type=int, default=1012)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--max_length", type=int, default=256)
parser.add_argument("--char_limit_guard", type=int, default=8000,
                    help="Task 3 only: loose character pre-slice before tokenizing, well "
                         "beyond any --max_length in tokens -- purely to avoid feeding "
                         "very long articles whole into the tokenizer. Not an eval "
                         "truncation; --max_length (in tokens) is what actually bounds "
                         "what gets scored.")
parser.add_argument("--device",     type=str, default="auto")
parser.add_argument("--layer",      type=int, default=-1,
                    help="hidden_states index for representation tasks (retrieval, "
                         "FLORES xSIM++, NLI probe). -1 = final layer. Use N//2 to "
                         "match alternating-middle training (Qwen3-1.7B: 14).")
parser.add_argument("--n_show",     type=int, default=5,
                    help="Sample predictions to display per task")
parser.add_argument("--nli_probe_n", type=int, default=40000,
                    help="XNLI train examples used to fit the Task 5 linear probe")
parser.add_argument("--skip_nli_probe", action="store_true",
                    help="Skip Task 5 (supervised NLI linear probe)")
args = parser.parse_args()

DATA = Path(args.data_dir)
OUT  = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)

model_slug = args.model.replace("/", "_")
results = {"model": args.model, "tasks": {}}

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def banner(title):
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}", flush=True)

def log(msg):
    print(f"  {msg}", flush=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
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
_layer_desc = "final" if args.layer == -1 else f"index {args.layer}"
log(f"Representation tasks pool hidden_states[{args.layer}] ({_layer_desc})")
results["repr_layer"] = args.layer

# ─────────────────────────────────────────────
# TASK 1 -- CROSS-LINGUAL RETRIEVAL (Tatoeba)
# ─────────────────────────────────────────────
banner("Task 1/3  Cross-Lingual Retrieval  (Tatoeba EN-TR)")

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
    hidden = out.hidden_states[args.layer]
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

# Sample retrievals to inspect embedding quality
log(f"\n  Sample EN -> TR retrievals (top-3):")
for i in range(min(args.n_show, len(en_sentences))):
    top3 = np.argsort(sim_matrix[i])[::-1][:3]
    hit  = "OK" if top3[0] == i else "MISS"
    log(f"  [{hit}] EN query : {en_sentences[i].strip()[:70]}")
    log(f"        True TR  : {tr_sentences[i].strip()[:70]}")
    for rank, j in enumerate(top3):
        marker = " <-- CORRECT" if j == i else ""
        log(f"        Rank {rank+1} (sim={sim_matrix[i][j]:.3f}): {tr_sentences[j].strip()[:70]}{marker}")
    log("")

# Similarity score distribution (sanity check)
diag_sims  = np.array([sim_matrix[i, i] for i in range(len(en_sentences))])
off_sims   = sim_matrix[~np.eye(len(en_sentences), dtype=bool)]
log(f"  Similarity stats -- correct pairs: mean={diag_sims.mean():.3f}  std={diag_sims.std():.3f}")
log(f"  Similarity stats -- random pairs:  mean={off_sims.mean():.3f}  std={off_sims.std():.3f}")
log(f"  Margin (correct - random mean): {diag_sims.mean() - off_sims.mean():.4f}")

rank1_idx     = np.argmax(sim_matrix, axis=1)        # for each EN query, top-1 TR index
correct_count = int(np.sum(rank1_idx == np.arange(len(en_sentences))))
r_at_1        = correct_count / len(en_sentences)
log(f"\n  R@1: {r_at_1:.4f}  ({correct_count}/{len(en_sentences)})")

# Hub analysis -- which TR sentences are over-retrieved as rank-1
hub_counter = Counter(rank1_idx.tolist())
top_hubs    = hub_counter.most_common(20)
log("\n  Hub analysis  (over-retrieved TR sentences)")
log("  Top-20 TR sentences chosen as rank-1 across all EN queries:")
for tr_idx, count in top_hubs:
    log(f"    {count:>4}x  [idx={tr_idx}]  {tr_sentences[tr_idx].strip()[:70]}")

results["tasks"]["retrieval"] = {
    "dataset": "Tatoeba EN-TR",
    "n_pairs":          len(ds_tatoeba),
    "R@1":              round(r_at_1, 4),
    "sim_correct_mean": round(float(diag_sims.mean()), 4),
    "sim_random_mean":  round(float(off_sims.mean()), 4),
    "top_hubs":         [
        {"tr_idx": int(idx), "count": int(c), "text": tr_sentences[idx].strip()[:120]}
        for idx, c in top_hubs[:10]
    ],
}

# ─────────────────────────────────────────────
# TASK 2 -- ZERO-SHOT NLI (log-likelihood scoring)
# ─────────────────────────────────────────────
banner("Task 2/3  Zero-Shot NLI  (XNLI Turkish)")

ds_xnli = load_from_disk(str(DATA / "xnli_tr"))["test"]
if args.xnli_n < len(ds_xnli):
    ds_xnli = ds_xnli.select(range(args.xnli_n))

log(f"Examples: {len(ds_xnli)}")

LABEL_MAP = {0: "entailment", 1: "neutral", 2: "contradiction"}

# MMLU-style multiple choice: single-token answers (" A"/" B"/" C") eliminate
# length and suffix-token bias. The choices are grounded in the prompt itself.

LABEL_COMPLETIONS = {
    0: " A",   # entailment   (Evet)
    1: " B",   # neutral      (Belirsiz)
    2: " C",   # contradiction (Hayır)
}

def score_completion(premise, hypothesis, completion):
    """
    Score P(completion | prompt) via next-token log-likelihoods.
    prompt + completion is tokenized together to avoid boundary artifacts.
    """
    prompt = (
        f"Öncül: {premise}\n"
        f"Hipotez: {hypothesis}\n"
        f"A) Evet, hipotez öncülden çıkar.\n"
        f"B) Belirsiz.\n"
        f"C) Hayır, hipotez öncülle çelişir.\n"
        f"Cevap:"
    )
    full_text = prompt + completion

    enc_prompt = tokenizer(prompt, return_tensors="pt",
                           truncation=True, max_length=args.max_length)
    enc_full   = tokenizer(full_text, return_tensors="pt",
                           truncation=True, max_length=args.max_length).to(model.device)

    prompt_len = enc_prompt["input_ids"].shape[1]

    with torch.no_grad():
        out    = model(**enc_full)
        logits = out.logits[0]                         # (T, vocab)

    # logits[t] predicts token at position t+1
    # completion tokens start at position prompt_len in enc_full
    completion_logits = logits[prompt_len - 1 : -1]    # (C, vocab)
    completion_ids    = enc_full["input_ids"][0, prompt_len:]   # (C,)

    if completion_ids.shape[0] == 0:
        return float("-inf")

    log_probs    = torch.log_softmax(completion_logits, dim=-1)
    token_scores = log_probs[torch.arange(len(completion_ids)), completion_ids]
    return token_scores.mean().item()

def predict_nli(premise, hypothesis):
    scores = {
        label_id: score_completion(premise, hypothesis, completion)
        for label_id, completion in LABEL_COMPLETIONS.items()
    }
    return max(scores, key=scores.get), scores

# Full evaluation — collect samples inline
correct     = 0
pred_counts = {0: 0, 1: 0, 2: 0}
samples     = []

for i, example in enumerate(ds_xnli):
    pred, scores = predict_nli(example["premise"], example["hypothesis"])
    pred_counts[pred] += 1
    if pred == example["label"]:
        correct += 1
    if i < args.n_show:
        samples.append({
            "premise":    example["premise"],
            "hypothesis": example["hypothesis"],
            "true":       example["label"],
            "pred":       pred,
            "scores":     scores,
        })
    if i % 500 == 0 and i > 0:
        log(f"  Progress: {i}/{len(ds_xnli)}  acc so far: {correct / (i + 1):.4f}")

nli_acc = correct / len(ds_xnli)

# Print sample predictions
log(f"\n  Sample NLI predictions (first {args.n_show}):")
for s in samples:
    hit = "OK" if s["pred"] == s["true"] else "MISS"
    log(f"  [{hit}] Premise:    {s['premise'][:70]}")
    log(f"        Hypothesis: {s['hypothesis'][:70]}")
    log(f"        True: {LABEL_MAP[s['true']]:15}  Pred: {LABEL_MAP[s['pred']]}")
    score_str = "  ".join(
        f"{LABEL_MAP[k]}={v:.3f}" for k, v in sorted(s["scores"].items())
    )
    log(f"        Scores: {score_str}")
    log("")

dist_str = ", ".join(f"{LABEL_MAP[k]}={v}" for k, v in pred_counts.items())
log(f"  NLI Accuracy:           {nli_acc:.4f}  ({correct}/{len(ds_xnli)})")
log(f"  Prediction distribution: {dist_str}")

results["tasks"]["nli"] = {
    "dataset":           "XNLI Turkish",
    "n_examples":        len(ds_xnli),
    "accuracy":          round(nli_acc, 4),
    "pred_distribution": {LABEL_MAP[k]: v for k, v in pred_counts.items()},
}

# ─────────────────────────────────────────────
# TASK 3 -- TURKISH PERPLEXITY
# ─────────────────────────────────────────────
banner("Task 3/3  Turkish Perplexity  (Wikipedia held-out)")

ds_wiki = load_from_disk(str(DATA / args.wiki_dataset))
if isinstance(ds_wiki, DatasetDict):
    ds_wiki = ds_wiki["train"]

if args.wiki_dataset == "turkish_wikipedia":
    # legacy raw set: carve out the held-out slice ourselves (nothing else consumes
    # the first 90%, this just keeps eval off any index range a future training run
    # might sample from)
    total      = len(ds_wiki)
    held_start = int(total * 0.9)
    ds_wiki    = ds_wiki.select(range(held_start, min(held_start + args.wiki_n, total)))
    log(f"Articles: {len(ds_wiki)}  (source={args.wiki_dataset}, held-out from index {held_start})")
else:
    # already a pre-built held-out / decontaminated pool -- just take the first N
    ds_wiki = ds_wiki.select(range(min(args.wiki_n, len(ds_wiki))))
    log(f"Articles: {len(ds_wiki)}  (source={args.wiki_dataset})")

def compute_perplexity(texts):
    total_loss   = 0.0
    total_tokens = 0
    per_article  = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt",
                        truncation=True, max_length=args.max_length).to(model.device)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < 2:
            continue
        with torch.no_grad():
            out  = model(**enc, labels=input_ids)
            loss = out.loss.item()
        n_tokens      = input_ids.shape[1] - 1
        total_loss   += loss * n_tokens
        total_tokens += n_tokens
        per_article.append(math.exp(loss))
    avg_loss = total_loss / total_tokens if total_tokens > 0 else float("inf")
    return math.exp(avg_loss), per_article

texts = [ex["text"][:args.char_limit_guard] for ex in ds_wiki if ex["text"].strip()]
log(f"Computing perplexity on {len(texts)} articles...")
ppl, per_article = compute_perplexity(texts)

ppls = np.array(per_article)
log(f"\n  Perplexity stats: min={ppls.min():.2f}  median={np.median(ppls):.2f}"
    f"  mean={ppls.mean():.2f}  max={ppls.max():.2f}")

log(f"\n  Sample article perplexities (first {args.n_show}):")
for i in range(min(args.n_show, len(ds_wiki))):
    try:
        title = ds_wiki[i]["title"]
    except Exception:
        title = f"article_{i}"
    log(f"    {title[:50]:50s}  ppl={per_article[i]:.2f}")

log(f"\n  Turkish Perplexity (token-weighted): {ppl:.2f}")

results["tasks"]["perplexity_tr"] = {
    "dataset":         args.wiki_dataset,
    "decontaminated":  args.wiki_dataset != "turkish_wikipedia",
    "n_articles":      len(texts),
    "max_length_tokens": args.max_length,
    "char_limit_guard": args.char_limit_guard,
    "perplexity":       round(ppl, 2),
    "ppl_min":          round(float(ppls.min()), 2),
    "ppl_median":       round(float(np.median(ppls)), 2),
    "ppl_max":          round(float(ppls.max()), 2),
    "note": ("NOT comparable to pre-decontamination runs (results/eval_pre_decontam/): "
             "different article pool and/or different token truncation."),
}

# ─────────────────────────────────────────────
# TASK 4 -- FLORES-200 xSIM++ (EN-TR devtest)
# ─────────────────────────────────────────────
banner("Task 4/4  FLORES-200 xSIM++  (EN-TR devtest)")

ds_flores = load_from_disk(str(DATA / "flores_plus_en_tr"))
flores_en_sents = ds_flores["en"]["text"][:args.flores_n]
flores_tr_sents = ds_flores["tr"]["text"][:args.flores_n]
log(f"Pairs: {len(flores_en_sents)}")

log("Encoding English sentences...")
emb_flores_en = encode_all(flores_en_sents)
log("Encoding Turkish sentences...")
emb_flores_tr = encode_all(flores_tr_sents)

def xsim_plus_plus(emb_src, emb_tgt, k=4):
    """LASER margin scoring → xSIM++  (bidirectional, averaged)."""
    src = emb_src / (np.linalg.norm(emb_src, axis=1, keepdims=True) + 1e-9)
    tgt = emb_tgt / (np.linalg.norm(emb_tgt, axis=1, keepdims=True) + 1e-9)
    sim = src @ tgt.T                                           # (N, N)
    knn_tgt_mean = np.partition(sim, -k, axis=1)[:, -k:].mean(axis=1)  # (N,)
    knn_src_mean = np.partition(sim, -k, axis=0)[-k:, :].mean(axis=0)  # (N,)
    margin = 2 * sim / (knn_tgt_mean[:, None] + knn_src_mean[None, :] + 1e-9)
    n = len(emb_src)
    fwd = np.sum(np.argmax(margin, axis=1) == np.arange(n)) / n
    bwd = np.sum(np.argmax(margin, axis=0) == np.arange(n)) / n
    return (fwd + bwd) / 2, fwd, bwd, margin

log("Computing xSIM++...")
xsim_pp, xsim_fwd, xsim_bwd, margin = xsim_plus_plus(emb_flores_en, emb_flores_tr)

log(f"\n  Sample EN -> TR retrievals (margin-scored, top-3):")
for i in range(min(args.n_show, len(flores_en_sents))):
    top3 = np.argsort(margin[i])[::-1][:3]
    hit  = "OK" if top3[0] == i else "MISS"
    log(f"  [{hit}] EN: {flores_en_sents[i].strip()[:70]}")
    log(f"        TR: {flores_tr_sents[i].strip()[:70]}")
    for rank, j in enumerate(top3):
        marker = " <-- CORRECT" if j == i else ""
        log(f"        Rank {rank+1} (margin={margin[i][j]:.3f}): {flores_tr_sents[j].strip()[:70]}{marker}")
    log("")

log(f"  xSIM++ (avg):   {xsim_pp:.4f}")
log(f"  xSIM++ (EN→TR): {xsim_fwd:.4f}")
log(f"  xSIM++ (TR→EN): {xsim_bwd:.4f}")

# Hub analysis -- margin-scored rank-1 distribution (EN→TR direction)
flores_rank1 = np.argmax(margin, axis=1)
flores_hubs  = Counter(flores_rank1.tolist()).most_common(20)
log("\n  Hub analysis  (over-retrieved TR sentences, margin-scored)")
log("  Top-20 TR sentences chosen as rank-1 across all EN queries:")
for tr_idx, count in flores_hubs:
    log(f"    {count:>4}x  [idx={tr_idx}]  {flores_tr_sents[tr_idx].strip()[:70]}")

results["tasks"]["flores_xsim"] = {
    "dataset":    "FLORES-200 EN-TR devtest",
    "n_pairs":    len(flores_en_sents),
    "xSIM++":     round(xsim_pp, 4),
    "xSIM++_fwd": round(xsim_fwd, 4),
    "xSIM++_bwd": round(xsim_bwd, 4),
    "top_hubs":   [
        {"tr_idx": int(idx), "count": int(c), "text": flores_tr_sents[idx].strip()[:120]}
        for idx, c in flores_hubs[:10]
    ],
}

# ─────────────────────────────────────────────
# TASK 5 -- SUPERVISED NLI LINEAR PROBE  (XNLI Turkish)
# ─────────────────────────────────────────────
# Frozen-embedding probe: model is a fixed feature extractor; a small
# LogisticRegression is trained on [u, v, |u-v|, u*v] of premise/hypothesis
# embeddings. Removes the letter-prior bias that saturates the Task 2 zero-shot
# metric. A hypothesis-only control (features = v alone) reports how much of the
# accuracy is genuine premise->hypothesis reasoning vs XNLI annotation artefacts.
if not args.skip_nli_probe:
    banner("Task 5/5  Supervised NLI Linear Probe  (XNLI Turkish)")

    xnli_probe = load_from_disk(str(DATA / "xnli_tr"))
    nli_train = xnli_probe["train"].shuffle(seed=42).select(
        range(min(args.nli_probe_n, len(xnli_probe["train"])))
    )
    nli_test = xnli_probe["test"]
    log(f"Probe train={len(nli_train)}  test={len(nli_test)}")

    def _l2(x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)

    def nli_features(prem_emb, hyp_emb):
        u, v = _l2(prem_emb), _l2(hyp_emb)
        return np.concatenate([u, v, np.abs(u - v), u * v], axis=1)

    log("Encoding probe TRAIN premises/hypotheses...")
    tr_u = encode_all(nli_train["premise"])
    tr_v = encode_all(nli_train["hypothesis"])
    log("Encoding probe TEST premises/hypotheses...")
    te_u = encode_all(nli_test["premise"])
    te_v = encode_all(nli_test["hypothesis"])
    ytr = np.array(nli_train["label"])
    yte = np.array(nli_test["label"])

    def fit_probe(Xtr, Xte):
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
        clf.fit(scaler.transform(Xtr), ytr)
        pred = clf.predict(scaler.transform(Xte))
        return (
            float(accuracy_score(yte, pred)),
            float(f1_score(yte, pred, average="macro")),
            confusion_matrix(yte, pred, labels=[0, 1, 2]).tolist(),
            {LABEL_MAP[k]: int((pred == k).sum()) for k in [0, 1, 2]},
        )

    log("Fitting FULL probe  [u, v, |u-v|, u*v]...")
    full_acc, full_f1, full_cm, full_dist = fit_probe(
        nli_features(tr_u, tr_v), nli_features(te_u, te_v)
    )
    log("Fitting HYPOTHESIS-ONLY control  [v]...")
    hyp_acc, hyp_f1, hyp_cm, hyp_dist = fit_probe(_l2(tr_v), _l2(te_v))

    log(f"\n  Probe (full)      acc={full_acc:.4f}  macro-F1={full_f1:.4f}  dist={full_dist}")
    log(f"  Hyp-only control  acc={hyp_acc:.4f}  macro-F1={hyp_f1:.4f}  dist={hyp_dist}")
    log(f"  Reasoning gain (full - hyp_only): {full_acc - hyp_acc:+.4f}   (chance=0.333)")
    log("  Full-probe confusion (rows=true ent/neu/con, cols=pred):")
    for row, name in zip(full_cm, ["ent", "neu", "con"]):
        log(f"    {name}: {row}")

    results["tasks"]["nli_probe"] = {
        "dataset":            "XNLI Turkish",
        "method":             "linear probe [u,v,|u-v|,u*v] on masked-mean-pool embeddings",
        "train_n":            len(nli_train),
        "test_n":             len(nli_test),
        "accuracy":           round(full_acc, 4),
        "macro_f1":           round(full_f1, 4),
        "pred_distribution":  full_dist,
        "confusion_matrix":   full_cm,
        "hyp_only_accuracy":  round(hyp_acc, 4),
        "hyp_only_macro_f1":  round(hyp_f1, 4),
        "reasoning_gain":     round(full_acc - hyp_acc, 4),
    }

# ─────────────────────────────────────────────
# SAVE RESULTS
# ─────────────────────────────────────────────
banner("RESULTS SUMMARY")

layer_tag = "" if args.layer == -1 else f"_layer{args.layer}"
out_path = OUT / f"{model_slug}{layer_tag}_eval.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"""
  Model:               {args.model}
  Retrieval R@1:       {results['tasks']['retrieval']['R@1']}
  NLI Accuracy:        {results['tasks']['nli']['accuracy']}
  NLI Pred Dist:       {results['tasks']['nli']['pred_distribution']}
  TR Perplexity:       {results['tasks']['perplexity_tr']['perplexity']}
  FLORES xSIM++:       {results['tasks']['flores_xsim']['xSIM++']}
  NLI Probe Acc:       {results['tasks'].get('nli_probe', {}).get('accuracy', 'skipped')} """
      f"""(hyp-only={results['tasks'].get('nli_probe', {}).get('hyp_only_accuracy', '-')})

  Saved to: {out_path}
""", flush=True)
