"""
exams.py
========
EXAMS Turkish (mhardalov/exams, crosslingual_tr) multiple-choice eval.

Scores each choice (A..E, varies per example) by log-likelihood of " A".." E"
continuations and picks the highest. Choice labels come from the dataset; most
items are A-D but some include E. Auto-detects base vs instruct via
tokenizer.chat_template:
  - instruct -> apply_chat_template + add_generation_prompt
  - base     -> plain "Cevap:" prompt
By default, evaluates only examples shorter than 512 prompt+answer tokens.
Output filenames include the maximum-length filter to distinguish subset results.

Usage:
    python exams.py --model Qwen/Qwen3-8B-Base
    python exams.py --model google/gemma-2-9b-it
"""

import argparse
import faulthandler
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

faulthandler.enable(file=sys.stderr, all_threads=True)

# ─────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model",      type=str, required=True)
parser.add_argument("--output_dir", type=str, default="../results")
parser.add_argument("--split",      type=str, default="validation",
                    choices=["validation", "train"],
                    help="EXAMS crosslingual_tr has only train/validation (no test)")
parser.add_argument("--n",          type=int, default=None,
                    help="cap example count (debug)")
parser.add_argument("--max_length", type=int, default=512,
                    help="Initial token budget; expanded to fit retained examples without truncation")
parser.add_argument("--length_cutoff", type=int, default=512,
                    help="Evaluate examples strictly shorter than this full prompt+answer token count")
parser.add_argument("--device",     type=str, default="auto")
parser.add_argument("--n_show",     type=int, default=5)
parser.add_argument("--force_base", action="store_true",
                    help="Use plain 'Cevap:' prompt even if tokenizer has a chat_template")
args = parser.parse_args()
if args.length_cutoff < 1 or args.max_length < 1:
    parser.error("Require length_cutoff >= 1 and max_length >= 1")

OUT = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)
model_slug = args.model.replace("/", "_")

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

has_chat_template = tokenizer.chat_template is not None
is_instruct = has_chat_template and not args.force_base
if args.force_base and has_chat_template:
    log("Mode: base (plain prompt) -- forced via --force_base; chat_template ignored")
else:
    log(f"Mode: {'instruct (chat_template)' if is_instruct else 'base (plain prompt)'}")

# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
banner(f"EXAMS Turkish  (crosslingual_tr / {args.split})")

ds = load_dataset("mhardalov/exams", "crosslingual_tr", split=args.split)
if args.n is not None and args.n < len(ds):
    ds = ds.select(range(args.n))
log(f"Examples: {len(ds)}")

CHOICES = ["A", "B", "C", "D", "E"]  # EXAMS-TR uses A-D mostly, occasionally E

# ─────────────────────────────────────────────
# PROMPTING + SCORING
# ─────────────────────────────────────────────
def build_prompt(stem, choice_texts, choice_labels):
    body_lines = [stem, ""]
    for label, text in zip(choice_labels, choice_texts):
        body_lines.append(f"{label}) {text}")
    body = "\n".join(body_lines)

    if is_instruct:
        instruction = body + "\n\nSadece tek harfle cevap ver: A, B, C veya D."
        messages = [{"role": "user", "content": instruction}]
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        # Qwen3 chain-of-thought disable (mirrors eval_baseline_instruct.py)
        try:
            return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)
    return body + "\n\nCevap:"

def score_completion(prompt, completion):
    """Mean log-prob of `completion` tokens conditioned on `prompt`."""
    full_text = prompt + completion

    enc_prompt = tokenizer(prompt, return_tensors="pt",
                           truncation=True, max_length=args.max_length)
    enc_full   = tokenizer(full_text, return_tensors="pt",
                           truncation=True, max_length=args.max_length).to(model.device)

    prompt_len = enc_prompt["input_ids"].shape[1]

    with torch.no_grad():
        logits = model(**enc_full).logits[0]              # (T, vocab)

    completion_logits = logits[prompt_len - 1 : -1]       # (C, vocab)
    completion_ids    = enc_full["input_ids"][0, prompt_len:]  # (C,)

    if completion_ids.shape[0] == 0:
        return float("-inf")

    log_probs    = torch.log_softmax(completion_logits, dim=-1)
    token_scores = log_probs[torch.arange(len(completion_ids)), completion_ids]
    return token_scores.mean().item()

def predict(example):
    q = example["question"]
    stem = q["stem"]
    chs  = q["choices"]
    texts  = chs["text"]
    labels = chs["label"]
    prompt = build_prompt(stem, texts, labels)
    # Instruct: chat template already ends with whitespace (e.g. "\n\n" after </think>),
    # so a leading-space completion (" C") sits off-distribution and biases scoring (notably toward C).
    # Base: prompt ends with "Cevap:", needs the leading space so " C" tokenizes as a single natural token.
    completion_fmt = "{}" if is_instruct else " {}"
    scores = {lbl: score_completion(prompt, completion_fmt.format(lbl)) for lbl in labels}
    pred   = max(scores, key=scores.get)
    return pred, scores, prompt, stem, texts, labels

# Filter using the same prompt and answer formatting as scoring.
# Keep the source dataset intact; select only the requested evaluation subset.
n_before_length_filter = len(ds)
retained_indices = []
retained_lengths = []
for index, example in enumerate(ds):
    question = example["question"]
    choices = question["choices"]
    prompt = build_prompt(question["stem"], choices["text"], choices["label"])
    prefix = "" if is_instruct else " "
    length = max(len(tokenizer(prompt + prefix + label, truncation=False)["input_ids"])
                 for label in choices["label"])
    if length < args.length_cutoff:
        retained_indices.append(index)
        retained_lengths.append(length)
ds = ds.select(retained_indices)
log(f"Length filter (< {args.length_cutoff} tokens): {len(ds)}/{n_before_length_filter} retained")
if not len(ds):
    raise ValueError("No examples remain after the maximum-length filter")
args.max_length = max(args.max_length, max(retained_lengths))
context_limit = getattr(model.config, "max_position_embeddings", None)
if context_limit is not None and args.max_length > context_limit:
    raise ValueError(f"Required token budget {args.max_length} exceeds context limit {context_limit}")
log(f"Scoring token budget: {args.max_length} (retained answers will not be truncated)")

# Print prompt for the first example so we can visually verify
_demo_pred, _, _demo_prompt, *_ = predict(ds[0])
log("\n  Prompt demo (first example):")
for line in _demo_prompt.split("\n"):
    log(f"    {line}")
log("")

# ─────────────────────────────────────────────
# EVAL LOOP
# ─────────────────────────────────────────────
correct     = 0
pred_counts = Counter({c: 0 for c in CHOICES})
samples     = []
n_total     = 0

for i, ex in enumerate(ds):
    try:
        pred, scores, _, stem, texts, labels = predict(ex)
    except Exception as e:
        log(f"  [skip] example {i}: {type(e).__name__}: {e}")
        continue
    n_total += 1
    pred_counts[pred] += 1
    true = ex["answerKey"]
    if pred == true:
        correct += 1
    if len(samples) < args.n_show:
        samples.append({
            "stem":   stem,
            "choices": list(zip(labels, texts)),
            "true":   true,
            "pred":   pred,
            "scores": scores,
        })
    if i % 50 == 0 and i > 0:
        log(f"  Progress: {i}/{len(ds)}  acc so far: {correct / n_total:.4f}")

acc = correct / n_total if n_total else 0.0

log(f"\n  Sample predictions (first {args.n_show}):")
for s in samples:
    hit = "OK" if s["pred"] == s["true"] else "MISS"
    log(f"  [{hit}] {s['stem'][:80]}")
    for lbl, txt in s["choices"]:
        marker = "  <-- TRUE" if lbl == s["true"] else (
            "  <-- PRED" if lbl == s["pred"] else ""
        )
        log(f"        {lbl}) {txt[:70]}{marker}")
    score_str = "  ".join(f"{k}={v:.3f}" for k, v in sorted(s["scores"].items()))
    log(f"        scores: {score_str}")
    log("")

log(f"  EXAMS-TR accuracy:        {acc:.4f}  ({correct}/{n_total})")
log(f"  Prediction distribution:  {dict(pred_counts)}")

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
banner("RESULTS")

results = {
    "model": args.model,
    "dataset": "EXAMS Turkish (mhardalov/exams, crosslingual_tr)",
    "split": args.split,
    "n_examples": n_total,
    "length_cutoff": args.length_cutoff,
    "max_length": args.max_length,
    "n_before_length_filter": n_before_length_filter,
    "n_removed_long": n_before_length_filter - len(ds),
    "retained_indices": retained_indices,
    "length_definition": "max token count of prompt + choice label",

    "accuracy": round(acc, 4),
    "pred_distribution": dict(pred_counts),
    "method": (
        "chat_template + log-likelihood" if is_instruct
        else ("plain prompt + log-likelihood (forced base mode)"
              if args.force_base and has_chat_template
              else "plain prompt + log-likelihood")
    ),
    "force_base": args.force_base,
}

suffix = "_exams_base_eval.json" if args.force_base else "_exams_eval.json"
out_path = OUT / f"{model_slug}_lt{args.length_cutoff}{suffix}"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"""
  Model:      {args.model}
  Accuracy:   {acc:.4f}
  Pred dist:  {dict(pred_counts)}
  Saved to:   {out_path}
""", flush=True)
