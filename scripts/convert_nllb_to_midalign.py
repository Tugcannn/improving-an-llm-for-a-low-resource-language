"""Convert NLLB EN-TR parquet splits to mid-align mode-2 JSON.

Each line: {prefix, text, text_parallel_0, text_parallel_1}
  - prefix = ""                       (no task prompt; plain Turkish LM)
  - text = Turkish sentence           (LM/task objective)
  - text_parallel_0 = English         (contrastive pair, side 0)
  - text_parallel_1 = Turkish         (contrastive pair, side 1 == text)
"""
import argparse, json
from pathlib import Path
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--src_dir", default=str(Path.home() / "project/data/datasets/nllb_align_en_tr_200k_2k_2k"))
ap.add_argument("--out_dir", default=str(Path.home() / "mid-align/data/nllb_tr"))
args = ap.parse_args()

src = Path(args.src_dir)
out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

splits = {"train": "train-00000.parquet",
          "validation": "validation-00000.parquet",
          "test": "test-00000.parquet"}

for split, fname in splits.items():
    fp = src / fname
    if not fp.exists():
        print(f"  skip {split}: {fp} not found"); continue
    ds = load_dataset("parquet", data_files=str(fp))["train"]
    dst = out / f"{split}.json"
    with open(dst, "w", encoding="utf-8") as f:
        for r in ds:
            f.write(json.dumps({
                "prefix": "",
                "text": r["tr_text"],
                "text_parallel_0": r["en_text"],
                "text_parallel_1": r["tr_text"],
            }, ensure_ascii=False) + "\n")
    print(f"  {split}: {len(ds)} lines -> {dst}")
print("done")
