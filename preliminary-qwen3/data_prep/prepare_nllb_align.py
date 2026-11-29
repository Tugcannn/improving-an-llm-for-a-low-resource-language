"""
prepare_nllb_align.py
=====================
Build a ~200K-pair EN-TR parallel set for the alignment objective (L_align)
from the NLLB / allenai/nllb mined bitext.

The allenai/nllb HF dataset is loading-script based (nllb.py), which recent
`datasets` versions refuse to run. The eng_Latn-tur_Latn pair lives in NLLB's
CCMatrix tier, served as a single gzipped TSV from statmt:
    https://data.statmt.org/cc-matrix/en-tr.bitextf.tsv.gz   (~3.3GB gz)
Minimal CCMatrix format, one pair per line, TAB-separated:
    laser_score <TAB> english_sentence <TAB> turkish_sentence
The file is sorted by laser_score descending, so the LASER>=1.06 pairs are a
prefix -- we read from the top and stop once we have enough.

Filters (per spec):
    drop laser_score < LASER_MIN (1.06)
    drop empty EN/TR
    drop eval-set overlap (exact string match vs Tatoeba / XNLI / FLORES views)
    drop exact-duplicate pairs
    drop EN/TR token ratio outside [RATIO_MIN, RATIO_MAX] = [0.33, 3.0]
    accept top pairs until TARGET_PAIRS

Output (parquet, directly loadable + .info.json), columns:
    en_input_ids (list<int32>), tr_input_ids (list<int32>),
    en_n_tokens (int32), tr_n_tokens (int32),
    en_text (str), tr_text (str), laser_score (float32)

Download the gz once (needs internet, e.g. login node):
    curl -L https://data.statmt.org/cc-matrix/en-tr.bitextf.tsv.gz \
         -o ~/project/data/raw/en-tr.bitextf.tsv.gz
Then filter (light enough for the login node; ~300K lines read):
    python prepare_nllb_align.py
"""
import argparse, gzip, json, os, random
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from transformers import logging as hf_logging
hf_logging.set_verbosity_error()

# ───────────────────────── args ─────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--save_dir", default=str(Path.home() / "project/data/datasets"))
ap.add_argument("--name", default="nllb_align_en_tr_200k")
ap.add_argument("--gz_path", default=str(Path.home() / "project/data/raw/en-tr.bitextf.tsv.gz"),
                help="local CCMatrix en-tr gz (score<TAB>en<TAB>tr, score-sorted desc)")
ap.add_argument("--target_pairs", type=int, default=200_000)
ap.add_argument("--laser_min", type=float, default=1.06)   # drop pairs below this LASER3 score
ap.add_argument("--ratio_min", type=float, default=0.33)   # EN/TR token-count ratio bounds
ap.add_argument("--ratio_max", type=float, default=3.0)
ap.add_argument("--sample", choices=["random", "top"], default="random",
                help="random: uniform reservoir over the whole laser>=min pool (dilutes the "
                     "religious-text overrepresentation at top scores); top: highest scores first")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--buffer_overshoot", type=float, default=1.1,  # headroom for ratio/dedup drops
                help="random mode: reservoir size = target * overshoot")
ap.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B-Base")
ap.add_argument("--eval_dir", default=str(Path.home() / "project/data/datasets"))
ap.add_argument("--eval_files", nargs="*", default=[
    "tatoeba_en_tr_view.jsonl", "xnli_tr_view.jsonl", "flores_en_tr_view.jsonl"])
ap.add_argument("--batch_rows", type=int, default=2000)        # candidates per tokenize batch
ap.add_argument("--flush_examples", type=int, default=20_000)  # examples per parquet row-group flush
args = ap.parse_args()

OUT = Path(args.save_dir) / args.name
OUT.mkdir(parents=True, exist_ok=True)

def banner(t): print(f"\n{'-'*64}\n  {t}\n{'-'*64}", flush=True)

gz = Path(args.gz_path)
if not gz.exists():
    raise SystemExit(
        f"gz not found: {gz}\nDownload it first (needs internet):\n"
        f"  curl -L https://data.statmt.org/cc-matrix/en-tr.bitextf.tsv.gz -o {gz}")

# ───────────────────────── eval-overlap blocklist ─────────────────────────
# Held-out eval sets must never appear in the parallel training data.
# Schema-agnostic: collect every string value from each jsonl record.
def collect_strings(obj, out):
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            out.add(s)
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect_strings(v, out)

banner("Loading eval-overlap blocklist (Tatoeba / XNLI / FLORES)")
EVAL_STRINGS = set()
for fn in args.eval_files:
    p = Path(args.eval_dir) / fn
    if not p.exists():
        print(f"  WARNING: eval file missing, skipped: {p}", flush=True)
        continue
    n0 = len(EVAL_STRINGS)
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                collect_strings(json.loads(line), EVAL_STRINGS)
    print(f"  {fn}: +{len(EVAL_STRINGS)-n0:,} strings", flush=True)
print(f"  total blocklist strings: {len(EVAL_STRINGS):,}", flush=True)

# ───────────────────────── tokenizer ─────────────────────────
banner(f"Loading tokenizer: {args.tokenizer}")
tok = AutoTokenizer.from_pretrained(args.tokenizer)

# ───────────────────────── output ─────────────────────────
SCHEMA = pa.schema([
    ("en_input_ids", pa.list_(pa.int32())),
    ("tr_input_ids", pa.list_(pa.int32())),
    ("en_n_tokens", pa.int32()),
    ("tr_n_tokens", pa.int32()),
    ("en_text", pa.string()),
    ("tr_text", pa.string()),
    ("laser_score", pa.float32()),
])
writer = pq.ParquetWriter(str(OUT / "train-00000.parquet"), SCHEMA, compression="zstd")
buf = {k: [] for k in SCHEMA.names}

def flush():
    if not buf["en_n_tokens"]:
        return
    writer.write_table(pa.table(buf, schema=SCHEMA))
    for k in buf:
        buf[k].clear()

# ───────────────────────── counters ─────────────────────────
lines_read = 0
drop_laser = drop_malformed = drop_empty = drop_overlap = drop_dup = drop_ratio = 0
kept = 0
seen_pairs = set()
ratio_hist = Counter()
ratio_kept_sum = 0.0
min_kept_score = 1e9

def ratio_bucket(r):
    for hi in (0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 2.0):
        if r <= hi:
            return f"<= {hi}"
    return "> 2.0"

# cand_* hold cheap-filtered rows awaiting batched tokenization
cand_en, cand_tr, cand_score = [], [], []

def drain_candidates():
    """Tokenize the candidate batch, apply the ratio filter, write accepted pairs."""
    global kept, ratio_kept_sum, drop_ratio, min_kept_score
    if not cand_en:
        return
    en_ids = tok(cand_en, add_special_tokens=False)["input_ids"]
    tr_ids = tok(cand_tr, add_special_tokens=False)["input_ids"]
    for en, tr, sc, eids, tids in zip(cand_en, cand_tr, cand_score, en_ids, tr_ids):
        ne, nt = len(eids), len(tids)
        if ne == 0 or nt == 0:
            drop_ratio += 1
            continue
        r = ne / nt
        if r < args.ratio_min or r > args.ratio_max:
            drop_ratio += 1
            continue
        buf["en_input_ids"].append(eids); buf["tr_input_ids"].append(tids)
        buf["en_n_tokens"].append(ne); buf["tr_n_tokens"].append(nt)
        buf["en_text"].append(en); buf["tr_text"].append(tr)
        buf["laser_score"].append(sc)
        kept += 1; ratio_kept_sum += r
        ratio_hist[ratio_bucket(r)] += 1
        min_kept_score = min(min_kept_score, sc)
        if len(buf["en_n_tokens"]) >= args.flush_examples:
            flush()
        if kept >= args.target_pairs:
            break
    cand_en.clear(); cand_tr.clear(); cand_score.clear()

banner(f"Reading {gz.name} -> target {args.target_pairs:,} pairs  [sample={args.sample}]  "
       f"(laser>={args.laser_min}, ratio in [{args.ratio_min}, {args.ratio_max}])")

def feed(en, tr, score):
    """Push a survivor into the candidate batch; tokenize + write when full. Returns True to stop."""
    cand_en.append(en); cand_tr.append(tr); cand_score.append(score)
    if len(cand_en) >= args.batch_rows:
        drain_candidates()
        if kept >= args.target_pairs:
            return True
    return False

if args.sample == "top":
    # file is score-sorted desc -> read from the top, accept until target, stop early
    stop = False
    with gzip.open(gz, "rt", encoding="utf-8") as f:
        for line in f:
            lines_read += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                drop_malformed += 1; continue
            score_s, en, tr = parts
            try:
                score = float(score_s)
            except ValueError:
                drop_malformed += 1; continue
            if score < args.laser_min:
                drop_laser += 1; break          # rest is below threshold too
            en, tr = en.strip(), tr.strip()
            if not en or not tr:
                drop_empty += 1; continue
            if en in EVAL_STRINGS or tr in EVAL_STRINGS:
                drop_overlap += 1; continue
            if (en, tr) in seen_pairs:
                drop_dup += 1; continue
            seen_pairs.add((en, tr))
            if feed(en, tr, score):
                stop = True
            if lines_read % 200_000 == 0:
                print(f"  read={lines_read:,}  kept={kept:,}  last_score={score:.4f}  "
                      f"(overlap={drop_overlap} dup={drop_dup} ratio={drop_ratio})", flush=True)
            if stop:
                break
    if not stop:
        drain_candidates()

else:
    # random: uniform reservoir over the whole laser>=min pool (dilutes top-score religious overrep).
    # Cheap filters (score/empty/overlap/dedup) applied during the scan; reservoir holds raw text,
    # then the buffer is tokenized + ratio-filtered + truncated to target. Memory ~ buffer size.
    rng = random.Random(args.seed)
    K = int(args.target_pairs * args.buffer_overshoot)
    reservoir = []      # list of (en, tr, score)
    n_pool = 0          # cheap-filtered candidates seen (reservoir denominator)
    with gzip.open(gz, "rt", encoding="utf-8") as f:
        for line in f:
            lines_read += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                drop_malformed += 1; continue
            score_s, en, tr = parts
            try:
                score = float(score_s)
            except ValueError:
                drop_malformed += 1; continue
            if score < args.laser_min:
                drop_laser += 1; break          # sorted desc -> done
            en, tr = en.strip(), tr.strip()
            if not en or not tr:
                drop_empty += 1; continue
            if en in EVAL_STRINGS or tr in EVAL_STRINGS:
                drop_overlap += 1; continue
            # NOTE: no global dedup here -- a pool-wide seen-set OOMs the 4GB login node.
            # Exact dups are ~0 in this data; we dedup within the reservoir below instead.
            n_pool += 1
            if len(reservoir) < K:
                reservoir.append((en, tr, score))
            else:
                j = rng.randint(0, n_pool - 1)
                if j < K:
                    reservoir[j] = (en, tr, score)
            if lines_read % 1_000_000 == 0:
                print(f"  scanned={lines_read:,}  pool={n_pool:,}  reservoir={len(reservoir):,}  "
                      f"last_score={score:.4f}  (overlap={drop_overlap} dup={drop_dup})", flush=True)
    print(f"  pool (laser>={args.laser_min}): {n_pool:,}  reservoir held: {len(reservoir):,}", flush=True)
    rng.shuffle(reservoir)   # de-bias residual reservoir order before the target truncation
    seen = set()             # dedup only within the (small) reservoir
    stop = False
    for en, tr, score in reservoir:
        if (en, tr) in seen:
            drop_dup += 1; continue
        seen.add((en, tr))
        if feed(en, tr, score):
            stop = True; break
    if not stop:
        drain_candidates()

flush()
writer.close()

# ───────────────────────── report + info.json ─────────────────────────
banner("DONE")
info = {
    "source": "NLLB / CCMatrix en-tr (https://data.statmt.org/cc-matrix/en-tr.bitextf.tsv.gz)",
    "tokenizer": args.tokenizer,
    "task": "EN-TR parallel for alignment objective (L_align: mean-pooled cosine)",
    "selection": ("uniform random (reservoir) over the laser>=min pool; dilutes top-score "
                  f"religious overrepresentation; seed={args.seed}" if args.sample == "random"
                  else "top pairs by LASER score (file is score-sorted desc); accept until target"),
    "sample_mode": args.sample,
    "filters": {
        "laser_min": args.laser_min,
        "ratio_min": args.ratio_min,
        "ratio_max": args.ratio_max,
        "eval_overlap_removed": args.eval_files,
        "exact_pair_dedup": True,
    },
    "stats": {
        "lines_read": lines_read,
        "drop_laser_below_min": drop_laser,
        "drop_malformed": drop_malformed,
        "drop_empty": drop_empty,
        "drop_eval_overlap": drop_overlap,
        "drop_exact_dup": drop_dup,
        "drop_ratio": drop_ratio,
        "kept_pairs": kept,
        "min_kept_laser_score": round(min_kept_score, 4) if kept else None,
        "mean_en_tr_token_ratio": round(ratio_kept_sum / kept, 4) if kept else None,
    },
    "ratio_hist": dict(ratio_hist),
    "columns": SCHEMA.names,
    "file": "train-00000.parquet",
}
with open(OUT.parent / f"{args.name}.info.json", "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2, ensure_ascii=False)

for k, v in info["stats"].items():
    print(f"  {k:22}: {v:,}" if isinstance(v, int) else f"  {k:22}: {v}", flush=True)
print(f"\n  Output dir : {OUT}", flush=True)
print(f"  Info json  : {OUT.parent / (args.name + '.info.json')}", flush=True)
print(f"  Final      : {kept:,} pairs -> train-00000.parquet", flush=True)

# clean hard-exit (avoids tokenizers rust-thread GIL teardown noise)
os._exit(0)
