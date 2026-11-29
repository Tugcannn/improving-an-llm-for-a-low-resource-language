"""
eval_xnli.py
============
Scores an XNLI fine-tuned adapter on the held-out xnli_tr TEST split.

Companion to finetune_xnli.py. Self-contained: nothing is imported from
eval_generative.py, run_clm_lora.py or saas_trainer.py, and none of them are
modified. Only the test split is read here; finetune_xnli.py trains on train and
selects on validation, so test stays clean.

The prompt and the scoring rule are reproduced byte-for-byte from
eval_generative.py so a fine-tuned number sits on the same scale as the zero-shot
number it is being compared against. Both raw and contextually calibrated
accuracy are reported, for the same reason: the zero-shot table is calibrated,
and the letter prior does not vanish just because the model was fine-tuned.

It rebuilds the exact stack finetune_xnli.py trained:

    base  ->  merge alignment adapter (if any)  ->  load the XNLI adapter

The alignment adapter path is read from finetune_meta.json, not guessed. Scoring
an aligned arm on bare base weights would silently understate it, so a missing
meta file is an error rather than a default.

Usage
-----
    python scripts/eval_xnli.py --ft_adapter models/xnli-ft-saas-l21-margin0.10
    python scripts/eval_xnli.py --ft_adapter models/xnli-ft-base

    # zero-shot reference for the same stack, no fine-tuned adapter involved:
    python scripts/eval_xnli.py --alignment_adapter models/qwen25-1.5b-saas-l21-margin0.10 \
        --name zeroshot-saas-l21-margin
"""
import argparse, json
from collections import Counter
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

L2LETTER = {0: "A", 1: "B", 2: "C"}
LETTERS = ["A", "B", "C"]
# Same content-free inputs eval_generative.py uses for the letter prior.
CONTENT_FREE = ["N/A", "", "[MASK]"]


def build_prompt(tokenizer, is_instruct, premise, hypothesis):
    """Byte-for-byte eval_generative.py::_xnli_prompt. Keep in sync or the
    fine-tuned numbers stop being comparable to the zero-shot ones."""
    body = (f"Premise: {premise}\n"
            f"Hypothesis: {hypothesis}\n"
            f"A) Entailment: the hypothesis follows from the premise.\n"
            f"B) Neutral: the hypothesis neither clearly follows nor contradicts.\n"
            f"C) Contradiction: the hypothesis contradicts the premise.")
    if is_instruct:
        instruction = body + "\n\nAnswer with only a single letter: A, B or C."
        msgs = [{"role": "user", "content": instruction}]
        try:
            return tokenizer.apply_chat_template(
                msgs, enable_thinking=False, tokenize=False, add_generation_prompt=True)
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
    return body + "\n\nAnswer:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft_adapter", default=None,
                    help="XNLI fine-tuned adapter dir (contains finetune_meta.json)")
    ap.add_argument("--alignment_adapter", default=None,
                    help="score this alignment adapter zero-shot; ignored when --ft_adapter is given")
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--name", default=None, help="output name; default derived from the adapter dir")
    ap.add_argument("--data_dir", default=str(Path.home() / "project/data/datasets"))
    ap.add_argument("--output_dir", default=str(Path.home() / "mid-align/results/xnli_ft"))
    ap.add_argument("--n", type=int, default=5010)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--n_show", type=int, default=3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_model = args.base_model
    alignment_adapter = args.alignment_adapter
    if args.ft_adapter:
        meta_path = Path(args.ft_adapter) / "finetune_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{meta_path} missing. It records which alignment adapter was merged "
                f"before fine-tuning; without it the aligned arm would be scored on "
                f"bare base weights and silently understated.")
        with open(meta_path) as fh:
            meta = json.load(fh)
        base_model = args.base_model or meta["base_model"]
        alignment_adapter = meta.get("alignment_adapter")
        name = args.name or Path(args.ft_adapter).name
    else:
        name = args.name or (Path(alignment_adapter).name if alignment_adapter
                             else f"base_{base_model.split('/')[-1]}")

    print(f"=== name={name}", flush=True)
    print(f"=== base={base_model}", flush=True)
    print(f"=== alignment_adapter={alignment_adapter or '(none)'}", flush=True)
    print(f"=== ft_adapter={args.ft_adapter or '(none: zero-shot)'}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    is_instruct = tokenizer.chat_template is not None

    # Same flag block as eval_generative.py: contrastive branch dormant, plain LM head.
    config = AutoConfig.from_pretrained(base_model)
    for k, v in {"only_train_language_modeling": True, "only_train_contrastive": False,
                 "additional_loss_layer": 0, "contrastive_loss_temperature": 0.1,
                 "contrastive_loss_weight": 1.0, "distance_function": "cosine",
                 "contrastive_pooling_type": "mean", "unidirectional_contrastive_loss": False,
                 "inject_Ws": False, "alignment_matrices_path": None,
                 "apply_inverse": False}.items():
        setattr(config, k, v)

    model = AutoModelForCausalLM.from_pretrained(
        base_model, config=config, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to(device)

    # Order matters and mirrors training exactly: the XNLI adapter was fitted on top
    # of the MERGED alignment weights, so the merge has to happen first.
    if alignment_adapter:
        model = PeftModel.from_pretrained(model, alignment_adapter)
        model = model.merge_and_unload()
        print("=== alignment adapter merged", flush=True)
    if args.ft_adapter:
        model = PeftModel.from_pretrained(model, args.ft_adapter)
        print("=== xnli adapter loaded", flush=True)

    model.eval()
    model.config.use_cache = False

    @torch.no_grad()
    def ll_score(prompt, completion):
        """Mean log-likelihood of the completion tokens. Same rule as
        eval_generative.py::_ll_score, including the truncation length."""
        enc_p = tokenizer(prompt, return_tensors="pt", truncation=True,
                          max_length=args.max_length)
        enc_f = tokenizer(prompt + completion, return_tensors="pt", truncation=True,
                          max_length=args.max_length).to(device)
        plen = enc_p["input_ids"].shape[1]
        logits = model(**enc_f).logits[0]
        comp_logits = logits[plen - 1:-1]
        comp_ids = enc_f["input_ids"][0, plen:]
        if comp_ids.shape[0] == 0:
            return float("-inf")
        lp = torch.log_softmax(comp_logits, dim=-1)
        return lp[torch.arange(len(comp_ids)), comp_ids].mean().item()

    fmt = "{}" if is_instruct else " {}"

    # Contextual calibration (Zhao et al. 2021): the per-letter log-prob the model
    # assigns with no real content, averaged over content-free inputs.
    sums = {lt: [] for lt in LETTERS}
    for cf in CONTENT_FREE:
        p = build_prompt(tokenizer, is_instruct, cf, cf)
        for lt in LETTERS:
            sums[lt].append(ll_score(p, fmt.format(lt)))
    prior = {lt: sum(v) / len(v) for lt, v in sums.items()}
    print("=== letter prior: " + "  ".join(f"{k}={v:.3f}" for k, v in prior.items()), flush=True)

    ds = load_from_disk(str(Path(args.data_dir) / "xnli_tr"))["test"]
    if args.n and args.n < len(ds):
        ds = ds.select(range(args.n))
    print(f"=== test examples: {len(ds)}", flush=True)

    correct = correct_cal = n = 0
    pred_counts, pred_counts_cal = Counter(), Counter()
    conf = Counter()       # (true, pred)
    conf_cal = Counter()   # (true, pred_cal)
    records, shown = [], 0

    for ex in ds:
        prompt = build_prompt(tokenizer, is_instruct, ex["premise"], ex["hypothesis"])
        scores = {lt: ll_score(prompt, fmt.format(lt)) for lt in LETTERS}
        pred = max(scores, key=scores.get)
        cal = {lt: scores[lt] - prior[lt] for lt in LETTERS}
        pred_cal = max(cal, key=cal.get)
        true = L2LETTER[int(ex["label"])]

        n += 1
        pred_counts[pred] += 1
        pred_counts_cal[pred_cal] += 1
        conf[(true, pred)] += 1
        conf_cal[(true, pred_cal)] += 1
        correct += (pred == true)
        correct_cal += (pred_cal == true)
        records.append({"true": true, "pred": pred, "pred_cal": pred_cal,
                        "scores": {k: round(v, 5) for k, v in scores.items()}})

        if shown < args.n_show:
            shown += 1
            hit = "OK" if pred == true else "MISS"
            print(f"  [{hit}] P: {ex['premise'][:60]}  H: {ex['hypothesis'][:50]}", flush=True)
            print(f"        true={true} pred={pred} pred_cal={pred_cal}  "
                  + "  ".join(f"{k}={v:.3f}" for k, v in scores.items()), flush=True)

    acc = correct / n if n else 0.0
    acc_cal = correct_cal / n if n else 0.0

    def recalls(cmat):
        r = {}
        for t in LETTERS:
            tot = sum(v for (tt, _), v in cmat.items() if tt == t)
            r[t] = round(cmat.get((t, t), 0) / tot, 4) if tot else None
        return r

    def matrix(cmat):
        return {t: {p: cmat.get((t, p), 0) for p in LETTERS} for t in LETTERS}

    print(f"\nXNLI-TR accuracy            = {acc:.4f}  ({correct}/{n})  "
          f"pred_dist={dict(pred_counts)}", flush=True)
    print(f"XNLI-TR accuracy CALIBRATED = {acc_cal:.4f}  ({correct_cal}/{n})  "
          f"pred_dist={dict(pred_counts_cal)}", flush=True)
    print(f"per-class recall       : {recalls(conf)}", flush=True)
    print(f"per-class recall (cal) : {recalls(conf_cal)}", flush=True)
    print("confusion (cal)  rows=true cols=pred:", flush=True)
    for t in LETTERS:
        row = matrix(conf_cal)[t]
        print(f"   {t}: " + "  ".join(f"{p}={row[p]:4d}" for p in LETTERS), flush=True)

    result = {"name": name, "base_model": base_model,
              "alignment_adapter": alignment_adapter, "ft_adapter": args.ft_adapter,
              "dataset": "xnli_tr/test", "n_examples": n,
              "accuracy": round(acc, 4), "accuracy_calibrated": round(acc_cal, 4),
              "pred_distribution": dict(pred_counts),
              "pred_distribution_calibrated": dict(pred_counts_cal),
              "per_class_recall": recalls(conf),
              "per_class_recall_calibrated": recalls(conf_cal),
              "confusion": matrix(conf), "confusion_calibrated": matrix(conf_cal),
              "letter_prior": {k: round(v, 5) for k, v in prior.items()},
              "label_map": {"A": "entailment", "B": "neutral", "C": "contradiction"}}
    with open(out / f"{name}_xnli_test.json", "w") as fh:
        json.dump(result, fh, indent=2)
    with open(out / f"{name}_xnli_test_preds.json", "w") as fh:
        json.dump({"name": name, "records": records}, fh)
    print(f"\n=== saved -> {out / (name + '_xnli_test.json')}", flush=True)


if __name__ == "__main__":
    main()
