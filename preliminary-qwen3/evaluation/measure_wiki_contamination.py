"""
measure_wiki_contamination.py
==============================
Measures n-gram contamination between the TR-perplexity Wikipedia held-out
set and the actual monolingual training corpus (cosmos_tr_lm_packed1024_split),
then writes a "clean" held-out subset for a contamination-free perplexity eval.

Why token-id n-grams instead of word/text n-grams: the training corpus
(packed1024_split) stores only `input_ids` (docs are concatenated with EOS
and sliced into fixed 1024-token blocks -- no url/text column). Concatenating
its blocks back in file order exactly reconstructs the token stream the model
was actually trained on, with zero detokenization needed. Token-id n-grams
also avoid any detokenizer/normalization mismatch: this checks "did the model
see this exact token sequence", which is the thing that actually matters for
memorization, and is far cheaper than building a word-level n-gram set over
~500M tokens.

Membership set: a sorted-unique array of 64-bit n-gram hashes + np.searchsorted,
rather than a probabilistic bloom filter -- same O(1)-ish query cost and a
fraction of the code, with negligible (birthday-bound) collision risk at this
n (~490M).

Usage (run on SLURM lrz-cpu, NOT the login node -- ~4GB+ working set):
    python measure_wiki_contamination.py \
        --data_dir ../data/datasets \
        --wiki_n 200 --ngram_tokens 20 --clean_threshold 0.10
"""
import argparse
import time
from pathlib import Path
from urllib.parse import urlparse, unquote

import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
from datasets import load_from_disk, Dataset
from transformers import AutoTokenizer

TRAIN_TOKENIZER = "Qwen/Qwen3-8B-Base"  # must match prepare_cosmos_lm.py


def norm_title(url: str) -> str:
    """Wikipedia URL -> comparable page-title key. eval_baseline's turkish_wikipedia
    dataset synthesizes URLs with %20 for spaces; Cosmos's crawled URLs use real
    Wikipedia underscore-slugs -- unquote+normalize so both sides compare equal."""
    slug = urlparse(url or "").path.split("/wiki/")[-1]
    return unquote(slug).replace("_", " ").replace("%20", " ").strip().lower()


ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default=str(Path.home() / "project/data/datasets"))
ap.add_argument("--train_name", default="cosmos_tr_lm_packed1024_split")
ap.add_argument("--proxy_corpus_name", default="cosmos_tr_lm_500m",
                 help="unpacked variant of the same training pull -- used only to recover "
                      "wikipedia.org URLs (packed1024_split keeps no url/text) for the "
                      "title-overlap validation set, not for the containment measurement itself")
ap.add_argument("--wiki_name", default="turkish_wikipedia")
ap.add_argument("--wiki_n", type=int, default=200,
                 help="must match eval_baseline.py --wiki_n to check exactly what's scored")
ap.add_argument("--char_limit", type=int, default=1000,
                 help="matches eval_baseline.py's text[:1000] truncation")
ap.add_argument("--ngram_tokens", type=int, default=20,
                 help="~13 TR words in Qwen3 subword tokens (agglutinative morphology "
                      "splits into more subwords per word than English)")
ap.add_argument("--clean_threshold", type=float, default=0.10,
                 help="containment below this -> article kept in the clean subset")
ap.add_argument("--out_csv", default=str(Path.home() / "project/results/wiki_contamination.csv"))
ap.add_argument("--out_dataset", default=str(Path.home() / "project/data/datasets/wiki_clean_heldout"))
args = ap.parse_args()

DATA = Path(args.data_dir)


def banner(t):
    print(f"\n{'-'*64}\n  {t}\n{'-'*64}", flush=True)


def rolling_ngram_hashes(tok_ids: np.ndarray, n: int) -> np.ndarray:
    """Vectorized 64-bit polynomial hash of every length-n window (wrap-around
    uint64 arithmetic == implicit mod 2**64; no explicit modulo needed)."""
    L = len(tok_ids) - n + 1
    if L <= 0:
        return np.empty(0, dtype=np.uint64)
    tok64 = tok_ids.astype(np.uint64)
    h = np.zeros(L, dtype=np.uint64)
    mult = np.uint64(1000000007)
    w = np.uint64(1)
    for j in range(n):
        h += tok64[j:j + L] * w
        w *= mult
    # splitmix64-style avalanche so hash bits are well mixed for sort/search
    h ^= h >> np.uint64(33)
    h *= np.uint64(0xff51afd7ed558ccd)
    h ^= h >> np.uint64(33)
    return h


def windows_crossing_eos(tok_ids: np.ndarray, n: int, eos_id: int) -> np.ndarray:
    """Boolean mask (len = len(tok_ids)-n+1): True where the n-gram window
    contains an EOS token, i.e. spans two different source documents."""
    is_eos = (tok_ids == eos_id).astype(np.int32)
    cs = np.concatenate([[0], np.cumsum(is_eos)])
    L = len(tok_ids) - n + 1
    return (cs[n:n + L] - cs[0:L]) > 0


# ─────────────────────────────────────────────
# 1. Load + flatten the training token stream
# ─────────────────────────────────────────────
banner("Loading training corpus (packed1024_split / train)")
t0 = time.time()
train_path = DATA / args.train_name / "train-00000.parquet"
tbl = pq.read_table(train_path, columns=["input_ids"])
flat = pc.list_flatten(tbl.column("input_ids").combine_chunks())
train_tokens = flat.to_numpy(zero_copy_only=False).astype(np.uint32)
n_blocks = tbl.num_rows
print(f"  blocks={n_blocks:,}  tokens={len(train_tokens):,}  "
      f"({time.time()-t0:.1f}s)", flush=True)
del tbl, flat

banner("Loading tokenizer (must match training: " + TRAIN_TOKENIZER + ")")
tokenizer = AutoTokenizer.from_pretrained(TRAIN_TOKENIZER)
eos_id = tokenizer.eos_token_id
print(f"  eos_id={eos_id}", flush=True)

# ─────────────────────────────────────────────
# 1b. Title-overlap reference set (validation, NOT filtering)
# ─────────────────────────────────────────────
# packed1024_split has no url/text, so we recover wikipedia.org URLs from the
# unpacked proxy variant (same corpus pull, same filters, just not packed).
# This is used ONLY to sanity-check the n-gram test's recall -- articles that
# share a title with a training-corpus Wikipedia row are (probably) the same
# page, so they should show HIGH containment. It is never used to filter the
# clean subset (title match != content match; see report below).
banner("Loading training-side Wikipedia titles (validation reference, not a filter)")
proxy_tbl = pq.read_table(DATA / args.proxy_corpus_name / "data-00000.parquet", columns=["url"])
proxy_urls = proxy_tbl.column("url").to_pylist()
train_wiki_titles = {norm_title(u) for u in proxy_urls if u and "wikipedia.org" in u}
print(f"  distinct training wikipedia.org titles: {len(train_wiki_titles):,}", flush=True)
del proxy_tbl, proxy_urls

# ─────────────────────────────────────────────
# 2. Build the training n-gram membership set
# ─────────────────────────────────────────────
banner(f"Hashing training {args.ngram_tokens}-token n-grams")
t0 = time.time()
train_hashes = rolling_ngram_hashes(train_tokens, args.ngram_tokens)
valid = ~windows_crossing_eos(train_tokens, args.ngram_tokens, eos_id)
n_dropped = (~valid).sum()
train_hashes = train_hashes[valid]
train_hashes = np.unique(train_hashes)  # sorted + deduped
print(f"  raw windows={len(valid):,}  doc-boundary-dropped={n_dropped:,}  "
      f"unique n-grams={len(train_hashes):,}  ({time.time()-t0:.1f}s)", flush=True)
del train_tokens, valid

# ─────────────────────────────────────────────
# 3. Load the exact held-out Wikipedia slice eval_baseline.py scores
# ─────────────────────────────────────────────
banner("Loading Wikipedia held-out slice (mirrors eval_baseline.py)")
ds_wiki = load_from_disk(str(DATA / args.wiki_name))["train"]
total = len(ds_wiki)
held_start = int(total * 0.9)
ds_wiki = ds_wiki.select(range(held_start, min(held_start + args.wiki_n, total)))
print(f"  articles: {len(ds_wiki)}  (held-out from index {held_start}, pool={total - held_start})",
      flush=True)

# ─────────────────────────────────────────────
# 4. Per-article containment
# ─────────────────────────────────────────────
banner("Computing per-article n-gram containment")


def containment(article_ids: np.ndarray) -> tuple[float, int, int]:
    h = rolling_ngram_hashes(article_ids, args.ngram_tokens)
    if len(h) == 0:
        return 0.0, 0, 0
    idx = np.searchsorted(train_hashes, h)
    idx = np.clip(idx, 0, len(train_hashes) - 1)
    found = train_hashes[idx] == h
    return float(found.mean()), int(found.sum()), len(h)


rows = []
t0 = time.time()
for i, ex in enumerate(ds_wiki):
    text = (ex.get("text") or "")[:args.char_limit]
    if not text.strip():
        continue
    ids = np.array(tokenizer(text, add_special_tokens=False)["input_ids"], dtype=np.uint32)
    pct, matched, n_ngrams = containment(ids)
    rows.append({
        "id": ex.get("id", ""),
        "title": (ex.get("title") or "")[:80],
        "url": ex.get("url", ""),
        "title_overlap": norm_title(ex.get("url", "")) in train_wiki_titles,
        "n_tokens": len(ids),
        "n_ngrams": n_ngrams,
        "n_matched": matched,
        "containment": round(pct, 4),
    })
    if (i + 1) % 5000 == 0:
        print(f"  scored {i+1:,}/{len(ds_wiki):,}  ({time.time()-t0:.0f}s)", flush=True)

# ─────────────────────────────────────────────
# 5. Report
# ─────────────────────────────────────────────
import csv

Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

cont = np.array([r["containment"] for r in rows])
overlap_mask = np.array([r["title_overlap"] for r in rows])


def dist_report(label, c):
    if len(c) == 0:
        print(f"  {label}: (empty)")
        return
    print(f"  {label}  (n={len(c)})")
    print(f"    mean={c.mean():.4f}  median={np.median(c):.4f}")
    print(f"    0%={( c == 0).sum()}  0-10%={((c > 0) & (c < 0.10)).sum()}  "
          f"10-50%={((c >= 0.10) & (c < 0.50)).sum()}  >=50%={(c >= 0.50).sum()}")


banner("Report 1/3 -- full population (overall contamination rate)")
dist_report("all articles", cont)

banner("Report 2/3 -- title-overlap subset (recall validation, NOT a filter)")
print(f"  {overlap_mask.sum()} / {len(rows)} articles share a title with a training "
      f"wikipedia.org row.")
dist_report("title-overlap articles", cont[overlap_mask])
if overlap_mask.sum() > 0:
    tm = cont[overlap_mask].mean()
    if tm < 0.30:
        print(f"  WARNING: title-overlap subset mean containment ({tm:.4f}) is LOW.")
        print(f"  This suggests the n-gram test is under-counting real contamination --")
        print(f"  likely because eval-side (wiki dump export) and train-side (Cosmos web")
        print(f"  crawl) use different text-extraction pipelines for the *same* article,")
        print(f"  which breaks exact token n-gram matches even where content overlaps.")
        print(f"  Treat the clean-subset threshold below as optimistic, not proven-clean.")
    else:
        print(f"  Title-overlap subset shows high containment (mean={tm:.4f}) as expected --")
        print(f"  the n-gram test recovers known-duplicate articles, method looks sound.")

banner("Report 3/3 -- hidden contamination (containment >= threshold, NO title overlap)")
hidden_mask = (~overlap_mask) & (cont >= args.clean_threshold)
print(f"  {hidden_mask.sum()} / {len(rows)} articles: high n-gram containment despite no "
      f"title match (paraphrase/quote/partial reuse the title check would miss).")
hidden_rows = sorted((r for r, m in zip(rows, hidden_mask) if m),
                      key=lambda r: -r["containment"])[:10]
for r in hidden_rows:
    print(f"    containment={r['containment']:.3f}  {r['title']}")

print(f"\n  Full per-article CSV: {args.out_csv}")

# ─────────────────────────────────────────────
# 6. Clean subset
# ─────────────────────────────────────────────
banner(f"Building clean subset (containment < {args.clean_threshold})")
clean_ids = {r["id"] for r in rows if r["containment"] < args.clean_threshold}
ds_clean = ds_wiki.filter(lambda ex: ex["id"] in clean_ids)
print(f"  clean articles: {len(ds_clean)} / {len(rows)}", flush=True)
if len(ds_clean) < 100:
    print(f"  WARNING: fewer than 100 clean articles at threshold "
          f"{args.clean_threshold}. Consider raising --clean_threshold or "
          f"widening the held-out pool (--wiki_n) to draw from.", flush=True)

ds_clean.save_to_disk(args.out_dataset)
print(f"  saved -> {args.out_dataset}", flush=True)
