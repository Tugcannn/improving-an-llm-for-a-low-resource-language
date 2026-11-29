"""Add leakage-safe 2K validation and 2K test splits to the 200K NLLB train set."""

import argparse
import gzip
import json
import random
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def collect_strings(obj, output):
    if isinstance(obj, str):
        value = obj.strip()
        if value:
            output.add(value)
    elif isinstance(obj, dict):
        for value in obj.values():
            collect_strings(value, output)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            collect_strings(value, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path(__file__).parent / "datasets")
    parser.add_argument("--raw", type=Path, default=Path(__file__).parent / "raw/en-tr.bitextf.tsv.gz")
    parser.add_argument("--source_name", default="nllb_align_en_tr_200k")
    parser.add_argument("--output_name", default="nllb_align_en_tr_200k_2k_2k")
    parser.add_argument("--val_size", type=int, default=2_000)
    parser.add_argument("--test_size", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--laser_min", type=float, default=1.06)
    parser.add_argument("--ratio_min", type=float, default=0.33)
    parser.add_argument("--ratio_max", type=float, default=3.0)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B-Base")
    args = parser.parse_args()

    source_dir = args.data_dir / args.source_name
    train_path = source_dir / "train-00000.parquet"
    output_dir = args.data_dir / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    train_table = pq.read_table(train_path)
    if train_table.num_rows != 200_000:
        raise ValueError(f"Expected 200,000 train rows, found {train_table.num_rows:,}")

    # Block any sentence occurring in train or external evaluation datasets. Blocking
    # individual sides (not only exact pairs) prevents one-to-many leakage across splits.
    blocked = set(train_table["en_text"].to_pylist())
    blocked.update(train_table["tr_text"].to_pylist())
    eval_files = [
        "tatoeba_en_tr_view.jsonl",
        "xnli_tr_view.jsonl",
        "flores_en_tr_view.jsonl",
    ]
    for filename in eval_files:
        with (args.data_dir / filename).open(encoding="utf-8") as handle:
            for line in handle:
                collect_strings(json.loads(line), blocked)

    # Keep modest overshoot because token-ratio filtering happens after the scan.
    target = args.val_size + args.test_size
    reservoir_size = target * 3
    reservoir = []
    candidates_seen = 0
    rng = random.Random(args.seed)

    with gzip.open(args.raw, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            score_text, en_text, tr_text = parts
            try:
                score = float(score_text)
            except ValueError:
                continue
            if score < args.laser_min:
                break
            en_text, tr_text = en_text.strip(), tr_text.strip()
            if not en_text or not tr_text or en_text in blocked or tr_text in blocked:
                continue
            candidates_seen += 1
            row = (en_text, tr_text, score)
            if len(reservoir) < reservoir_size:
                reservoir.append(row)
            else:
                index = rng.randrange(candidates_seen)
                if index < reservoir_size:
                    reservoir[index] = row
            if line_number % 5_000_000 == 0:
                print(f"scanned={line_number:,} candidates={candidates_seen:,}", flush=True)

    rng.shuffle(reservoir)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    schema = train_table.schema
    accepted = []
    seen_en, seen_tr = set(), set()
    batch_size = 1_000
    for start in range(0, len(reservoir), batch_size):
        batch = reservoir[start : start + batch_size]
        en_ids = tokenizer([row[0] for row in batch], add_special_tokens=False)["input_ids"]
        tr_ids = tokenizer([row[1] for row in batch], add_special_tokens=False)["input_ids"]
        for (en_text, tr_text, score), en_tokens, tr_tokens in zip(batch, en_ids, tr_ids):
            if en_text in seen_en or tr_text in seen_tr or not en_tokens or not tr_tokens:
                continue
            ratio = len(en_tokens) / len(tr_tokens)
            if not args.ratio_min <= ratio <= args.ratio_max:
                continue
            seen_en.add(en_text)
            seen_tr.add(tr_text)
            accepted.append({
                "en_input_ids": en_tokens,
                "tr_input_ids": tr_tokens,
                "en_n_tokens": len(en_tokens),
                "tr_n_tokens": len(tr_tokens),
                "en_text": en_text,
                "tr_text": tr_text,
                "laser_score": score,
            })
            if len(accepted) == target:
                break
        if len(accepted) == target:
            break
    if len(accepted) != target:
        raise RuntimeError(f"Only found {len(accepted):,} valid held-out rows; need {target:,}")

    val_rows = accepted[: args.val_size]
    test_rows = accepted[args.val_size :]
    shutil.copy2(train_path, output_dir / "train-00000.parquet")
    pq.write_table(pa.Table.from_pylist(val_rows, schema=schema), output_dir / "validation-00000.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(test_rows, schema=schema), output_dir / "test-00000.parquet", compression="zstd")

    info = {
        "source": "NLLB / CCMatrix en-tr",
        "tokenizer": args.tokenizer,
        "seed": args.seed,
        "filters": {
            "laser_min": args.laser_min,
            "ratio_min": args.ratio_min,
            "ratio_max": args.ratio_max,
            "external_eval_overlap_removed": eval_files,
            "cross_split_sentence_overlap_removed": True,
        },
        "splits": {"train": 200_000, "validation": args.val_size, "test": args.test_size},
        "files": {
            "train": "train-00000.parquet",
            "validation": "validation-00000.parquet",
            "test": "test-00000.parquet",
        },
    }
    with (args.data_dir / f"{args.output_name}.info.json").open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)
    print(f"Wrote {output_dir}: train=200,000 validation={args.val_size:,} test={args.test_size:,}")


if __name__ == "__main__":
    main()
