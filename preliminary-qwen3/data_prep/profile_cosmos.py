"""
profile_cosmos.py
=================
Profiling pass for ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0 BEFORE the full
22GB download. Pulls a few shards spread across the corpus and reports:

  1. Token-length distribution (Qwen3 tokenizer)  -> buckets <100 / 100-512 / 512-1024 / 1024-10K / >10K
  2. Filter drop rates                              -> len<100, newline/token ratio>0.1, chunk>10K
  3. Surviving token count + avg tokens/row         -> extrapolate to 500M target (rows_needed)
  4. Domain distribution (from `url` column)        -> the corpus has NO source column

Run: python profile_cosmos.py
"""
import re
from collections import Counter
from urllib.parse import urlparse

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from transformers import AutoTokenizer

REPO = "ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0"
N_SHARDS = 114
SAMPLE_SHARDS = [0, 28, 57, 85, 113]        # spread across the corpus
TOK_SAMPLE_PER_SHARD = 5000                  # rows tokenized per shard (length/filter stats)

MIN_TOKENS = 100
MAX_NEWLINE_RATIO = 0.1
CHUNK_BIG = 10_000
CHUNK_SIZE = 1024

TOTAL_ROWS = 9_075_453

def banner(t): print(f"\n{'-'*64}\n  {t}\n{'-'*64}", flush=True)

banner("Loading Qwen3 tokenizer")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B-Base")
print("  vocab:", tok.vocab_size, flush=True)

# ---- download sample shards -------------------------------------------------
banner(f"Fetching {len(SAMPLE_SHARDS)} spread shards")
local = []
for s in SAMPLE_SHARDS:
    fn = f"data/train-{s:05d}-of-{N_SHARDS:05d}.parquet"
    p = hf_hub_download(REPO, fn, repo_type="dataset")
    local.append((s, p))
    print(f"  shard {s:5d} -> {p}", flush=True)

# ---- domain distribution over ALL urls in sample shards (cheap) -------------
banner("Domain distribution (all urls in sample shards)")
domains = Counter()
total_urls = 0
for s, p in local:
    urls = []
    for batch in pq.ParquetFile(p).iter_batches(batch_size=20_000, columns=["url"]):
        urls.extend(batch.column("url").to_pylist())
    total_urls += len(urls)
    for u in urls:
        try:
            host = urlparse(u).netloc.lower()
            if host.startswith("www."): host = host[4:]
        except Exception:
            host = "<parse-error>"
        domains[host] += 1
print(f"  {total_urls} urls, {len(domains)} distinct domains", flush=True)
for host, c in domains.most_common(25):
    print(f"    {c/total_urls*100:5.1f}%  {host}  ({c})", flush=True)

# ---- token length + filter stats on a sample -------------------------------
banner("Tokenizing sample rows for length / filter stats")
buckets = {"<100": 0, "100-512": 0, "512-1024": 0, "1024-10K": 0, ">10K": 0}
n_rows = 0
n_drop_short = 0
n_drop_newline = 0
n_chunked_rows = 0
chunks_from_big = 0
tokens_kept = 0          # tokens surviving all filters (incl. chunked pieces, dropping <1024 remainder? keep remainder)
tokens_raw = 0

def bucket(n):
    if n < 100: return "<100"
    if n < 512: return "100-512"
    if n < 1024: return "512-1024"
    if n <= CHUNK_BIG: return "1024-10K"
    return ">10K"

for s, p in local:
    # pull only the first TOK_SAMPLE_PER_SHARD rows, in small batches (low memory)
    texts = []
    for batch in pq.ParquetFile(p).iter_batches(batch_size=1000, columns=["text"]):
        texts.extend(batch.column("text").to_pylist())
        if len(texts) >= TOK_SAMPLE_PER_SHARD:
            break
    texts = texts[:TOK_SAMPLE_PER_SHARD]
    # tokenize in sub-batches without special tokens (raw text length)
    enc = []
    for i in range(0, len(texts), 500):
        enc.extend(tok(texts[i:i+500], add_special_tokens=False)["input_ids"])
    for t, ids in zip(texts, enc):
        n = len(ids)
        n_rows += 1
        tokens_raw += n
        buckets[bucket(n)] += 1
        # filter 1: too short
        if n < MIN_TOKENS:
            n_drop_short += 1
            continue
        # filter 2: newline/token ratio
        nl = t.count("\n")
        if n > 0 and nl / n > MAX_NEWLINE_RATIO:
            n_drop_newline += 1
            continue
        # filter 3: chunk big rows into 1024 pieces (no overlap)
        if n > CHUNK_BIG:
            n_chunked_rows += 1
            pieces = (n + CHUNK_SIZE - 1) // CHUNK_SIZE
            chunks_from_big += pieces
            tokens_kept += n
        else:
            tokens_kept += n
    print(f"  shard {s:5d}: cumulative rows={n_rows}", flush=True)

banner("LENGTH DISTRIBUTION (sample)")
for k, v in buckets.items():
    print(f"  {k:>10}: {v:7d}  ({v/n_rows*100:5.1f}%)", flush=True)

banner("FILTER DROP RATES (sample)")
kept = n_rows - n_drop_short - n_drop_newline
print(f"  rows sampled        : {n_rows}", flush=True)
print(f"  drop len<100        : {n_drop_short}  ({n_drop_short/n_rows*100:.1f}%)", flush=True)
print(f"  drop newline>0.1    : {n_drop_newline}  ({n_drop_newline/n_rows*100:.1f}%)", flush=True)
print(f"  rows surviving      : {kept}  ({kept/n_rows*100:.1f}%)", flush=True)
print(f"  rows chunked (>10K) : {n_chunked_rows}  -> {chunks_from_big} pieces of {CHUNK_SIZE}", flush=True)

banner("TOKEN YIELD / EXTRAPOLATION TO 500M")
avg_raw = tokens_raw / n_rows
avg_kept_per_sampled = tokens_kept / n_rows           # avg surviving tokens per *raw* row
survive_frac = kept / n_rows
print(f"  avg tokens/row (raw)            : {avg_raw:.1f}", flush=True)
print(f"  row survival fraction           : {survive_frac*100:.1f}%", flush=True)
print(f"  avg surviving tokens / raw row  : {avg_kept_per_sampled:.1f}", flush=True)
full_tokens_est = avg_kept_per_sampled * TOTAL_ROWS
print(f"  => est. tokens in FULL corpus after filtering: {full_tokens_est/1e9:.2f} B", flush=True)
rows_needed = int(500_000_000 / avg_kept_per_sampled)
print(f"  => raw rows needed to reach 500M tokens      : {rows_needed:,}  "
      f"({rows_needed/TOTAL_ROWS*100:.2f}% of corpus)", flush=True)
print(f"  => 500M reachable from Cosmos alone?         : {'YES' if full_tokens_est>500e6 else 'NO'}", flush=True)
