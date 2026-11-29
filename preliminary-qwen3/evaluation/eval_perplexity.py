"""
eval_perplexity.py
===================
Turkish Wikipedia perplexity ONLY -- a standalone extract of Task 3 from
eval_baseline.py, for when you don't need the full 5-task suite (retrieval,
XNLI, FLORES, NLI probe) and just want a fast PPL number per checkpoint.

Same decontaminated-eval logic as eval_baseline.py's Task 3: defaults to
wiki_clean_heldout (see evaluation/measure_wiki_contamination.py), no
character pre-truncation beyond a loose --char_limit_guard.

Article pool is shuffled (--seed) rather than taking the dataset's first
--wiki_n rows -- wiki_clean_heldout is sorted by title, so an unshuffled
head is dominated by runs of short taxonomy stubs (median ~34 tokens) and
is not representative. Articles under --min_tokens tokens are skipped so
the kept set doesn't mix ~30-token stubs with ~2500-token articles under
one token-weighted mean. PPL unit is one article, truncated at
--max_length tokens (as before). 95% CI via bootstrap resampling over
articles, re-aggregated with the same token-weighting as the point
estimate.

Usage:
    python eval_perplexity.py --model Qwen/Qwen3-1.7B-Base --data_dir ../data/datasets
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk, DatasetDict
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model",      type=str, required=True)
ap.add_argument("--data_dir",   type=str, default="./datasets")
ap.add_argument("--output_dir", type=str, default="./results")
ap.add_argument("--wiki_dataset", type=str, default="wiki_clean_heldout",
                help="'wiki_clean_heldout' = decontaminated (see measure_wiki_contamination.py); "
                     "'turkish_wikipedia' = legacy raw set, applies the original 90/10 split")
ap.add_argument("--wiki_n",     type=int, default=1000,
                help="number of qualifying (>= min_tokens) articles to keep")
ap.add_argument("--min_tokens", type=int, default=256,
                help="skip articles shorter than this many tokens, so the kept set doesn't mix "
                     "tiny stubs with long articles under one token-weighted mean")
ap.add_argument("--max_length", type=int, default=1024,
                help="truncation cap in tokens per article")
ap.add_argument("--char_limit_guard", type=int, default=8000,
                help="loose character pre-slice before tokenizing, well beyond --max_length "
                     "in tokens -- not an eval truncation, just avoids feeding very long "
                     "articles whole into the tokenizer")
ap.add_argument("--device",     type=str, default="auto")
ap.add_argument("--n_show",     type=int, default=5)
ap.add_argument("--n_bootstrap", type=int, default=1000,
                help="number of bootstrap resamples for the 95% CI")
ap.add_argument("--seed",       type=int, default=42)
args = ap.parse_args()

DATA = Path(args.data_dir)
OUT  = Path(args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)
model_slug = args.model.replace("/", "_")


def banner(t):
    print(f"\n{'─'*60}\n  {t}\n{'─'*60}", flush=True)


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

# ─────────────────────────────────────────────
# TURKISH PERPLEXITY
# ─────────────────────────────────────────────
banner("Turkish Perplexity (Wikipedia held-out)")

ds_wiki = load_from_disk(str(DATA / args.wiki_dataset))
if isinstance(ds_wiki, DatasetDict):
    ds_wiki = ds_wiki["train"]

if args.wiki_dataset == "turkish_wikipedia":
    total      = len(ds_wiki)
    held_start = int(total * 0.9)
    ds_pool    = ds_wiki.select(range(held_start, total))
    log(f"Held-out pool: {len(ds_pool)} articles (source={args.wiki_dataset}, from index {held_start})")
else:
    ds_pool = ds_wiki
    log(f"Pool: {len(ds_pool)} articles (source={args.wiki_dataset})")

ds_pool = ds_pool.shuffle(seed=args.seed)
log(f"Shuffled pool with seed={args.seed}; scanning for {args.wiki_n} articles with "
    f">= {args.min_tokens} tokens (truncated at {args.max_length})...")


def collect_and_score(ds_pool, wiki_n, min_tokens, char_limit_guard):
    total_loss      = 0.0
    total_tokens    = 0
    article_losses  = []   # (loss, n_tokens) per kept article -- for bootstrap
    kept_titles     = []
    kept_ppls       = []
    n_scanned       = 0
    n_skipped_short = 0
    for ex in ds_pool:
        n_scanned += 1
        text = ex["text"]
        if not text.strip():
            continue
        text = text[:char_limit_guard]
        enc = tokenizer(text, return_tensors="pt",
                        truncation=True, max_length=args.max_length).to(model.device)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < min_tokens:
            n_skipped_short += 1
            continue
        with torch.no_grad():
            out  = model(**enc, labels=input_ids)
            loss = out.loss.item()
        n_tokens      = input_ids.shape[1] - 1
        total_loss   += loss * n_tokens
        total_tokens += n_tokens
        article_losses.append((loss, n_tokens))
        kept_titles.append(ex.get("title", f"article_{n_scanned}"))
        kept_ppls.append(math.exp(loss))
        if len(article_losses) >= wiki_n:
            break
    ppl = math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")
    return ppl, article_losses, kept_titles, kept_ppls, n_scanned, n_skipped_short


def bootstrap_ci(article_losses, n_resamples, seed):
    """Resample articles with replacement; each resample's PPL uses the same
    token-weighted aggregation as the point estimate: exp(sum(loss*n_tok)/sum(n_tok))."""
    rng    = np.random.default_rng(seed)
    losses = np.array([l for l, _ in article_losses])
    ntoks  = np.array([n for _, n in article_losses])
    n      = len(losses)
    boot   = np.empty(n_resamples)
    for i in range(n_resamples):
        idx     = rng.integers(0, n, size=n)
        boot[i] = math.exp((losses[idx] * ntoks[idx]).sum() / ntoks[idx].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


ppl, article_losses, kept_titles, kept_ppls, n_scanned, n_skipped_short = collect_and_score(
    ds_pool, args.wiki_n, args.min_tokens, args.char_limit_guard)

if len(article_losses) < args.wiki_n:
    log(f"  WARNING: pool exhausted after scanning {n_scanned} articles -- only "
        f"{len(article_losses)}/{args.wiki_n} qualifying articles found "
        f"(skipped {n_skipped_short} for being < {args.min_tokens} tokens)")
else:
    log(f"  Scanned {n_scanned} articles to find {len(article_losses)} qualifying "
        f"(skipped {n_skipped_short} for being < {args.min_tokens} tokens)")

ppls = np.array(kept_ppls)
log(f"\n  Perplexity stats (per article): min={ppls.min():.2f}  median={np.median(ppls):.2f}"
    f"  mean={ppls.mean():.2f}  max={ppls.max():.2f}")

log(f"\n  Sample article perplexities (first {args.n_show}):")
for i in range(min(args.n_show, len(kept_titles))):
    log(f"    {kept_titles[i][:50]:50s}  ppl={kept_ppls[i]:.2f}")

log(f"\n  Turkish Perplexity (token-weighted): {ppl:.2f}")

log(f"\n  Bootstrapping 95% CI ({args.n_bootstrap} resamples)...")
ci_lo, ci_hi = bootstrap_ci(article_losses, args.n_bootstrap, args.seed)
log(f"  95% CI: [{ci_lo:.2f}, {ci_hi:.2f}]")

results = {
    "model": args.model,
    "task": "perplexity_tr",
    "dataset":           args.wiki_dataset,
    "decontaminated":    args.wiki_dataset != "turkish_wikipedia",
    "n_articles":        len(article_losses),
    "n_scanned":         n_scanned,
    "n_skipped_short":   n_skipped_short,
    "min_tokens":        args.min_tokens,
    "max_length_tokens": args.max_length,
    "char_limit_guard":  args.char_limit_guard,
    "seed":              args.seed,
    "perplexity":        round(ppl, 2),
    "ppl_ci_95":         [round(ci_lo, 2), round(ci_hi, 2)],
    "n_bootstrap":       args.n_bootstrap,
    "ppl_min":           round(float(ppls.min()), 2),
    "ppl_median":        round(float(np.median(ppls)), 2),
    "ppl_max":           round(float(ppls.max()), 2),
    "per_article": [
        {"ppl": round(a_ppl, 4), "loss": round(loss, 4), "n_tokens": n_tok}
        for a_ppl, (loss, n_tok) in zip(kept_ppls, article_losses)
    ],
    "note": ("NOT comparable to earlier runs (results/eval_pre_decontam/, or any run before "
             "random shuffling + min_tokens filtering was introduced): article pool selection "
             "changed from a fixed first-N slice of a title-sorted dataset (heavily biased "
             "toward short taxonomy stubs, median ~34 tokens) to a random sample filtered to "
             ">= min_tokens tokens."),
}

out_path = OUT / f"{model_slug}_ppl.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

banner("DONE")
log(f"Perplexity: {ppl:.2f}")
log(f"Saved -> {out_path}")
