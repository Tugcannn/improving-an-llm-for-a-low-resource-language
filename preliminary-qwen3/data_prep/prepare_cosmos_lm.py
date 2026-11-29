"""
prepare_cosmos_lm.py
====================
Build a ~500M-token Turkish causal-LM training set from
ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0  (Cosmos only).

Strategy (streaming, memory-bounded, login-node friendly):
    load_dataset(..., streaming=True).shuffle(seed=42, buffer_size=B)
    -> tokenize batches with Qwen3 tokenizer
    -> filter:  drop len < MIN_TOKENS
                drop newline/token ratio > MAX_NEWLINE_RATIO
                drop dictionary/lookup domains (quality)
                URL-based dedup
    -> chunk rows > CHUNK_BIG tokens into CHUNK_SIZE pieces (no overlap)
    -> accumulate until TARGET_TOKENS, write parquet shards incrementally

Output (parquet, directly loadable + .info.json), columns:
    input_ids (list<int32>), n_tokens (int32), url (str), source (str: domain), text (str)

Run on the LOGIN node (compute nodes have no internet for streaming):
    python prepare_cosmos_lm.py
"""
import argparse, json, re, hashlib, os
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from transformers import logging as hf_logging
hf_logging.set_verbosity_error()   # silence the >max_seq_len tokenizer warning (we chunk anyway)

# ───────────────────────── args ─────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--save_dir", default=str(Path.home() / "project/data/datasets"))
ap.add_argument("--name", default="cosmos_tr_lm_500m")
ap.add_argument("--target_tokens", type=int, default=500_000_000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--n_shards", type=int, default=12)  # # of spread shards to download & sample from
ap.add_argument("--min_tokens", type=int, default=100)
ap.add_argument("--max_newline_ratio", type=float, default=0.1)
ap.add_argument("--chunk_big", type=int, default=10_000)
ap.add_argument("--chunk_size", type=int, default=1024)
ap.add_argument("--pack", action="store_true",
                help="concat whole filtered docs with EOS, slice into fixed --seq_len blocks (zero waste)")
ap.add_argument("--seq_len", type=int, default=1024)  # fixed block size in --pack mode
ap.add_argument("--split", action="store_true",
                help="3-way train/val/test split, document-level via url hash (requires --pack)")
ap.add_argument("--val_frac", type=float, default=0.01)
ap.add_argument("--test_frac", type=float, default=0.004)
ap.add_argument("--batch_rows", type=int, default=1000)       # rows per tokenize batch
ap.add_argument("--flush_examples", type=int, default=20_000) # examples per parquet row-group flush
args = ap.parse_args()

REPO = "ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0"
OUT = Path(args.save_dir) / args.name
OUT.mkdir(parents=True, exist_ok=True)

def banner(t): print(f"\n{'-'*64}\n  {t}\n{'-'*64}", flush=True)

# ─── dictionary / lookup domain denylist (quality filter) ───
# substrings matched against the url host (www. stripped)
DICT_KEYWORDS = (
    "sozluk", "sözlük", "kelime", "wiktionary", "nedemek", "nedir",
    "atasozler", "atasözler", "deyim", "anlami", "anlamı", "esanlamli",
    "tdk.gov", "sesli", "lugat",
)
DICT_EXACT = {
    "seslisozluk.net", "nedir.ileilgili.org", "kelimeler.gen.tr",
    "tr.wiktionary.org", "nedemek.org", "kelimeler.net",
    "atasozlerivedeyimler.com.tr",
}

def host_of(url: str) -> str:
    try:
        h = urlparse(url).netloc.lower()
        return h[4:] if h.startswith("www.") else h
    except Exception:
        return ""

def is_dict_domain(host: str) -> bool:
    if host in DICT_EXACT:
        return True
    return any(k in host for k in DICT_KEYWORDS)

def norm_url(url: str) -> str:
    u = (url or "").strip().lower()
    u = u.split("#")[0]
    return u[:-1] if u.endswith("/") else u

# ───────────────────────── tokenizer ─────────────────────────
banner("Loading Qwen3 tokenizer")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B-Base")

# ───────────────────────── load shards (memory-mapped) ─────────────────────────
# Streaming OOM'd on the login node (large docs blow up the shuffle buffer), so we
# download a set of shards spread across the 114-shard corpus and memory-map them.
# shuffle() is then just an index permutation -> low, stable memory.
TOTAL_SHARDS = 114
step = max(1, TOTAL_SHARDS // args.n_shards)
shard_ids = list(range(0, TOTAL_SHARDS, step))[:args.n_shards]
banner(f"Downloading {len(shard_ids)} spread shards: {shard_ids}")
paths = []
for s in shard_ids:
    fn = f"data/train-{s:05d}-of-{TOTAL_SHARDS:05d}.parquet"
    paths.append(hf_hub_download(REPO, fn, repo_type="dataset"))
    print(f"  shard {s:5d} ready", flush=True)

banner(f"Loading {len(paths)} shards (memmap) + shuffle(seed={args.seed})")
ds = load_dataset("parquet", data_files=paths, split="train")
print(f"  rows available: {len(ds):,}", flush=True)
ds = ds.shuffle(seed=args.seed)

# ─── schema (packed blocks span multiple docs -> minimal schema) ───
if args.pack:
    SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("n_tokens", pa.int32())])
    EOS_ID = tok.eos_token_id if tok.eos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    print(f"  pack mode: seq_len={args.seq_len}, eos_id={EOS_ID} ({tok.convert_ids_to_tokens(EOS_ID)})", flush=True)
else:
    SCHEMA = pa.schema([
        ("input_ids", pa.list_(pa.int32())),
        ("n_tokens", pa.int32()),
        ("url", pa.string()),
        ("source", pa.string()),
        ("text", pa.string()),
    ])

# ─── splits: document-level via url hash (leak-free; random => domain-balanced) ───
if args.split:
    assert args.pack, "--split requires --pack (doc-level split must happen before packing)"
    v, t = args.val_frac, args.test_frac
    SPLIT_RANGES = [("val", 0.0, v), ("test", v, v + t), ("train", v + t, 1.0)]
else:
    SPLIT_RANGES = [("train", 0.0, 1.0)]

def route(url):
    h = (int(hashlib.md5((url or "").encode()).hexdigest(), 16) % 1_000_000) / 1_000_000
    for name, lo, hi in SPLIT_RANGES:
        if lo <= h < hi:
            return name
    return "train"

# per-split incremental writers / buffers / counters
SP = {}
for name, _, _ in SPLIT_RANGES:
    SP[name] = {
        "writer": pq.ParquetWriter(str(OUT / f"{name}-00000.parquet"), SCHEMA, compression="zstd"),
        "buf": {k: [] for k in SCHEMA.names},
        "tok_buf": [],           # rolling carry-over for packing
        "examples": 0,
        "tokens": 0,
        "src": Counter(),
    }

# ─── counters ───
rows_read = 0
drop_short = drop_newline = drop_dict = drop_dup = 0
n_chunked = chunks_made = drop_short_chunk = 0
seen_urls = set()
len_hist = Counter()              # bucketed token-length hist of kept examples

def total_tokens():
    return sum(st["tokens"] for st in SP.values())

def length_bucket(n):
    for hi in (128, 256, 512, 1024, 2048, 4096, 8192, args.chunk_big):
        if n <= hi:
            return f"<= {hi}"
    return f"> {args.chunk_big}"

def flush(name):
    st = SP[name]
    if not st["buf"]["n_tokens"]:
        return
    st["writer"].write_table(pa.table(st["buf"], schema=SCHEMA))
    for k in st["buf"]:
        st["buf"][k].clear()

def add_example(name, ids, url, host, text):
    st = SP[name]; b = st["buf"]
    b["input_ids"].append(ids); b["n_tokens"].append(len(ids))
    b["url"].append(url); b["source"].append(host); b["text"].append(text)
    st["examples"] += 1; st["tokens"] += len(ids); st["src"][host] += 1
    len_hist[length_bucket(len(ids))] += 1
    if len(b["n_tokens"]) >= args.flush_examples:
        flush(name)

def emit_block(name, block):
    st = SP[name]; b = st["buf"]
    b["input_ids"].append(block); b["n_tokens"].append(len(block))
    st["examples"] += 1; st["tokens"] += len(block)
    len_hist[length_bucket(len(block))] += 1
    if len(b["n_tokens"]) >= args.flush_examples:
        flush(name)

def pack_doc(name, ids, host):
    st = SP[name]; st["src"][host] += 1     # source dist of input docs (blocks mix docs)
    tb = st["tok_buf"]
    tb.extend(ids); tb.append(EOS_ID)        # document separator
    if len(tb) >= args.seq_len:
        nfull = len(tb) // args.seq_len
        for j in range(nfull):
            emit_block(name, tb[j * args.seq_len:(j + 1) * args.seq_len])
        st["tok_buf"] = tb[nfull * args.seq_len:]   # keep < seq_len remainder

banner(f"Building -> target {args.target_tokens/1e6:.0f}M tokens")

def process_batch(batch_texts, batch_urls):
    global rows_read, drop_short, drop_newline, drop_dict, drop_dup, n_chunked, chunks_made, drop_short_chunk
    if not batch_texts:
        return
    encs = tok(batch_texts, add_special_tokens=False)["input_ids"]
    for text, url, ids in zip(batch_texts, batch_urls, encs):
        rows_read += 1
        n = len(ids)
        # filter 1: too short
        if n < args.min_tokens:
            drop_short += 1
            continue
        # filter 2: newline / token ratio
        if n > 0 and text.count("\n") / n > args.max_newline_ratio:
            drop_newline += 1
            continue
        host = host_of(url)
        # quality: dictionary / lookup domains
        if is_dict_domain(host):
            drop_dict += 1
            continue
        # url-based dedup
        nu = norm_url(url)
        if nu in seen_urls:
            drop_dup += 1
            continue
        seen_urls.add(nu)
        sp = route(url)                      # document-level split assignment
        if args.pack:
            # concat whole doc into the split's rolling buffer; blocks emitted at seq_len
            pack_doc(sp, ids, host)
        elif n > args.chunk_big:
            # chunk big rows -> CHUNK_SIZE pieces (no overlap)
            n_chunked += 1
            for i in range(0, n, args.chunk_size):
                piece = ids[i:i + args.chunk_size]
                # drop the short remainder piece (keeps the <min_tokens rule post-chunk)
                if len(piece) < args.min_tokens:
                    drop_short_chunk += 1
                    continue
                chunks_made += 1
                add_example(sp, piece, url, host, tok.decode(piece))
        else:
            add_example(sp, ids, url, host, text)

for batch in ds.iter(batch_size=args.batch_rows):
    process_batch(list(batch["text"]), list(batch["url"]))
    if rows_read % 50_000 < args.batch_rows:
        ex = sum(st["examples"] for st in SP.values())
        per_split = " ".join(f"{n}={SP[n]['tokens']/1e6:.1f}M" for n, _, _ in SPLIT_RANGES)
        print(f"  read={rows_read:,}  kept_ex={ex:,}  tokens={total_tokens()/1e6:.1f}M  "
              f"[{per_split}]  (short={drop_short} dict={drop_dict} dup={drop_dup} nl={drop_newline})",
              flush=True)
    if total_tokens() >= args.target_tokens:
        break   # may overshoot target slightly within the last batch
# packing: the final < seq_len remainder in each tok_buf is intentionally dropped
for name in SP:
    flush(name)
    SP[name]["writer"].close()

# ───────────────────────── report + info.json ─────────────────────────
banner("DONE")
info = {
    "source": REPO,
    "tokenizer": "Qwen/Qwen3-8B-Base",
    "task": "Monolingual Turkish causal LM (next-token, cross-entropy)",
    "mix": "Cosmos only",
    "seed": args.seed,
    "packing": ({"enabled": True, "seq_len": args.seq_len, "eos_id": EOS_ID,
                 "scheme": "concat whole docs + EOS, slice to seq_len, drop final remainder"}
                if args.pack else {"enabled": False}),
    "filters": {
        "min_tokens": args.min_tokens,
        "max_newline_ratio": args.max_newline_ratio,
        "chunk_big": args.chunk_big,
        "chunk_size": args.chunk_size,
        "dict_domain_drop": True,
        "url_dedup": True,
    },
    "stats": {
        "rows_read": rows_read,
        "drop_short_len": drop_short,
        "drop_newline": drop_newline,
        "drop_dict_domain": drop_dict,
        "drop_url_dup": drop_dup,
        "rows_chunked": n_chunked,
        "chunks_made": chunks_made,
        "drop_short_chunk": drop_short_chunk,
        "out_examples": sum(st["examples"] for st in SP.values()),
        "out_tokens": total_tokens(),
    },
    "splits": {name: {"file": f"{name}-00000.parquet",
                      "examples": SP[name]["examples"],
                      "tokens": SP[name]["tokens"]} for name, _, _ in SPLIT_RANGES},
    "split_strategy": ("document-level via md5(url) hash; leak-free (a doc's tokens never "
                       "cross splits); random => domain-balanced in expectation"),
    "length_hist": dict(len_hist),
    "top_sources": dict(sum((st["src"] for st in SP.values()), Counter()).most_common(40)),
    "columns": SCHEMA.names,
}
with open(OUT.parent / f"{args.name}.info.json", "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)

for k, v in info["stats"].items():
    print(f"  {k:18}: {v:,}", flush=True)
print(f"\n  SPLITS:", flush=True)
for name, _, _ in SPLIT_RANGES:
    print(f"   {name:>6}: {SP[name]['examples']:>9,} examples  {SP[name]['tokens']/1e6:8.2f}M tokens"
          f"  -> {name}-00000.parquet", flush=True)
print(f"\n  Output dir : {OUT}", flush=True)
print(f"  Info json  : {OUT.parent / (args.name + '.info.json')}", flush=True)
print(f"  Final      : {sum(st['examples'] for st in SP.values()):,} examples, "
      f"{total_tokens()/1e6:.1f}M tokens across {len(SP)} split(s)", flush=True)

# clean hard-exit: skip interpreter finalization (avoids tokenizers/torch
# rust-thread GIL teardown crash, which is harmless but noisy)
os._exit(0)
