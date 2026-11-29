"""
download_eval_datasets.py
=========================
Downloads 3 evaluation datasets for model selection.

    1. Tatoeba EN-TR        -> Cross-lingual retrieval (R@1)
    2. XNLI Turkish         -> Zero-shot NLI (Accuracy)
    3. Turkish Wikipedia    -> Turkish perplexity (held-out split)

Usage:
    python download_eval_datasets.py
    python download_eval_datasets.py --save_dir /path/to/datasets
"""

import argparse
import json
from pathlib import Path
from datasets import load_dataset

# ─────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--save_dir", type=str, default="./datasets")
args = parser.parse_args()

ROOT = Path(args.save_dir)
ROOT.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def banner(title):
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}", flush=True)

def skip(name):
    if (ROOT / name).exists():
        print(f"  [SKIP] already exists -> {name}", flush=True)
        return True
    return False

def save_info(name, data):
    with open(ROOT / f"{name}.info.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

# ─────────────────────────────────────────────
# 1. TATOEBA EN-TR
# ─────────────────────────────────────────────
banner("1/3  Tatoeba EN-TR  (cross-lingual retrieval)")
if not skip("tatoeba_en_tr"):
    try:
        from datasets import DatasetDict
        ds = load_dataset("mteb/tatoeba-bitext-mining", trust_remote_code=True)
        # Filter only Turkish-English pairs
        tr_en = ds["test"].filter(lambda x: x["lang"] == "tur-eng")
        ds_tr = DatasetDict({"test": tr_en})
        ds_tr.save_to_disk(str(ROOT / "tatoeba_en_tr"))
        save_info("tatoeba_en_tr", {
            "task":    "Cross-lingual retrieval (R@1)",
            "source":  "mteb/tatoeba-bitext-mining filtered for tur-eng",
            "splits":  {"test": len(tr_en)},
            "columns": tr_en.column_names,
            "example": tr_en[0],
            "note":    "sentence1=Turkish, sentence2=English. First 1K used as layer analysis probe.",
            "warning": "DO NOT include in training data",
        })
        print(f"  [OK] {len(tr_en)} Turkish-English pairs", flush=True)
    except Exception as e:
        print(f"  [FAIL] {e}", flush=True)

# ─────────────────────────────────────────────
# 2. XNLI TURKISH
# ─────────────────────────────────────────────
banner("2/3  XNLI Turkish  (zero-shot NLI)")
if not skip("xnli_tr"):
    try:
        ds = load_dataset("xnli", "tr")
        ds.save_to_disk(str(ROOT / "xnli_tr"))
        save_info("xnli_tr", {
            "task":    "Zero-shot NLI (Accuracy)",
            "splits":  {k: len(v) for k, v in ds.items()},
            "columns": ds["test"].column_names,
            "labels":  {"0": "entailment", "1": "neutral", "2": "contradiction"},
            "warning": "DO NOT include in training data",
        })
        print(f"  [OK] test={len(ds['test'])}  val={len(ds['validation'])}", flush=True)
    except Exception as e:
        print(f"  [FAIL] {e}", flush=True)

# ─────────────────────────────────────────────
# 3. TURKISH WIKIPEDIA
# ─────────────────────────────────────────────
banner("3/3  Turkish Wikipedia  (Turkish perplexity)")
if not skip("turkish_wikipedia"):
    try:
        ds = load_dataset(
            "wikimedia/wikipedia",
            "20231101.tr",
            trust_remote_code=True,
        )
        ds.save_to_disk(str(ROOT / "turkish_wikipedia"))
        save_info("turkish_wikipedia", {
            "task":    "Turkish perplexity evaluation",
            "splits":  {k: len(v) for k, v in ds.items()},
            "columns": ds["train"].column_names,
            "note":    "Use last 10% as held-out eval split, rest for training",
        })
        print(f"  [OK] {len(ds['train'])} articles", flush=True)
    except Exception as e:
        print(f"  [FAIL] {e}", flush=True)

# ─────────────────────────────────────────────
# 4. FLORES-200 EN-TR  (kept in HF cache only)
# ─────────────────────────────────────────────
banner("4/4  FLORES+ EN-TR  (xSIM++ retrieval)")
if not skip("flores_plus_en_tr"):
    try:
        from datasets import DatasetDict
        flores_all = load_dataset("openlanguagedata/flores_plus", split="devtest")
        flores_en = flores_all.filter(lambda x: x["iso_639_3"] == "eng")
        flores_tr = flores_all.filter(lambda x: x["iso_639_3"] == "tur")
        ds_flores = DatasetDict({"en": flores_en, "tr": flores_tr})
        ds_flores.save_to_disk(str(ROOT / "flores_plus_en_tr"))
        save_info("flores_plus_en_tr", {
            "task":    "xSIM++ cross-lingual retrieval (EN-TR)",
            "source":  "openlanguagedata/flores_plus devtest, filtered eng+tur",
            "splits":  {"en": len(flores_en), "tr": len(flores_tr)},
            "columns": flores_en.column_names,
            "note":    "text column. 1012 pairs. en/tr splits aligned by index.",
            "warning": "DO NOT include in training data",
        })
        print(f"  [OK] EN={len(flores_en)}  TR={len(flores_tr)} pairs", flush=True)
    except Exception as e:
        print(f"  [FAIL] {e}", flush=True)

# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────
banner("SUMMARY")
datasets = [
    ("tatoeba_en_tr",     "Retrieval R@1"),
    ("xnli_tr",           "NLI Accuracy"),
    ("turkish_wikipedia", "TR Perplexity"),
]
for name, task in datasets:
    status = "OK     " if (ROOT / name).exists() else "MISSING"
    print(f"  [{status}]  {name:25}  ({task})")
status_f = "OK     " if (ROOT / "flores_plus_en_tr").exists() else "MISSING"
print(f"  [{status_f}]  {'flores_plus_en_tr':25}  (xSIM++ Retrieval)")

print(f"\n  Saved to: {ROOT.resolve()}\n")