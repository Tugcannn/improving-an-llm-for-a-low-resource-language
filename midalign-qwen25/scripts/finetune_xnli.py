"""
finetune_xnli.py
================
Second-stage supervised XNLI fine-tuning on top of an already-aligned model.

This is a CAPACITY DIAGNOSTIC, not a new alignment method. The zero-shot XNLI
collapse we measured (base 0.5980 -> aligned ~0.40 calibrated) has two possible
causes, and they call for opposite fixes:

    (a) the NLI information still lives in the representation, but mid-align
        broke the letter-readout path   -> fix the readout
    (b) mid-align destroyed the premise/hypothesis distinction itself
        -> no readout fix can help; the representation needs protecting

Giving each model a fresh adapter and real supervision separates them:

    aligned+FT  ~=  base+FT   ->  (a)  information intact
    aligned+FT  <<  base+FT   ->  (b)  information lost

Self-contained on purpose: nothing here is imported from run_clm_lora.py,
saas_trainer.py or eval_generative.py, and none of those files are touched. The
MidAlign / SAAS training path is completely unaffected by this script.

Two fork-specific details this script must respect:

  1. The vendored Qwen2ForCausalLM adds a contrastive branch. Setting
     only_train_language_modeling=True (plus the rest of the flag block below)
     makes out.loss plain LM cross-entropy.
  2. That same class calls self.report_metrics(...) unconditionally while
     training, and MultiTaskModuleMixin defines report_metrics at CLASS level --
     so hasattr() is always True and a plain HF Trainer (which never binds it)
     would hit "report_metrics() missing 1 required positional argument:
     'state'". We bind an inert instance-level no-op instead.

Usage
-----
    # aligned arm
    python scripts/finetune_xnli.py \
        --alignment_adapter models/qwen25-1.5b-saas-l21-margin0.10 \
        --output_dir models/xnli-ft-saas-l21-margin0.10

    # base control arm
    python scripts/finetune_xnli.py --output_dir models/xnli-ft-base
"""
import argparse, json, random
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          Trainer, TrainingArguments, set_seed)

# 0=entailment 1=neutral 2=contradiction -- identical to eval_generative.py.
L2LETTER = {0: "A", 1: "B", 2: "C"}


def build_prompt(tokenizer, is_instruct, premise, hypothesis):
    """Byte-for-byte the zero-shot prompt from eval_generative.py::_xnli_prompt.

    Duplicated rather than imported: eval_generative.py parses argv and loads a
    model at import time, so it cannot be imported. If that prompt ever changes,
    change it here too or the fine-tuned numbers stop being comparable to the
    zero-shot ones.
    """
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


def encode(tokenizer, prompt, completion, max_length):
    """input_ids for prompt+completion, labels masked to the completion only.

    Returns None when the example does not fit, or when appending the completion
    perturbs the prompt's own tokenisation (a merge across the boundary) -- in
    that case the -100 mask would land on the wrong positions, so the example is
    dropped rather than silently mislabelled.
    """
    ids_p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids_f = tokenizer(prompt + completion, add_special_tokens=False)["input_ids"]
    if len(ids_f) > max_length:
        return None
    if ids_f[:len(ids_p)] != ids_p or len(ids_f) <= len(ids_p):
        return None
    labels = [-100] * len(ids_p) + ids_f[len(ids_p):]
    return {"input_ids": ids_f, "labels": labels}


class PadCollator:
    """Right-pads a batch; label padding is -100 so it never enters the loss."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, features):
        width = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attn = [], [], []
        for f in features:
            gap = width - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_id] * gap)
            labels.append(f["labels"] + [-100] * gap)
            attn.append([1] * len(f["input_ids"]) + [0] * gap)
        return {"input_ids": torch.tensor(input_ids),
                "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}


def silence_report_metrics(module):
    """Bind an inert instance-level report_metrics wherever the class defines one.

    Instance attribute, never `del`: report_metrics also exists on the class via
    MultiTaskModuleMixin, so deleting would fall through to the class method,
    whose signature wants the `state` that only HfMultiTaskTrainer binds.
    """
    n = 0
    for m in module.modules():
        if hasattr(m, "report_metrics") and "report_metrics" not in vars(m):
            m.report_metrics = lambda **kw: None
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--alignment_adapter", default=None,
                    help="mid-align/SAAS adapter to merge in first; omit for the base control arm")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--data_dir", default=str(Path.home() / "project/data/datasets"))
    ap.add_argument("--n_train", type=int, default=50000)
    ap.add_argument("--n_val", type=int, default=2000, help="from xnli_tr/validation; test is never touched")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.1)
    ap.add_argument("--learning_rate", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"=== base={args.base_model}", flush=True)
    print(f"=== alignment_adapter={args.alignment_adapter or '(none: base control arm)'}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    is_instruct = tokenizer.chat_template is not None
    print(f"=== chat_template detected: {is_instruct}", flush=True)

    # Same flag block eval_generative.py uses, so out.loss is plain LM CE and the
    # fork's contrastive hooks stay dormant.
    config = AutoConfig.from_pretrained(args.base_model)
    for k, v in {"only_train_language_modeling": True, "only_train_contrastive": False,
                 "additional_loss_layer": 0, "contrastive_loss_temperature": 0.1,
                 "contrastive_loss_weight": 1.0, "distance_function": "cosine",
                 "contrastive_pooling_type": "mean", "unidirectional_contrastive_loss": False,
                 "inject_Ws": False, "alignment_matrices_path": None,
                 "apply_inverse": False}.items():
        setattr(config, k, v)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, config=config, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to(device)

    # Bake the alignment in, then forget it: merge_and_unload() folds BA into W and
    # returns a plain model, so the fresh LoRA below starts from the ALIGNED weights
    # and the two adapters can never interfere.
    if args.alignment_adapter:
        model = PeftModel.from_pretrained(model, args.alignment_adapter)
        model = model.merge_and_unload()
        print("=== alignment adapter merged into base weights", flush=True)

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    n_silenced = silence_report_metrics(model)
    print(f"=== report_metrics silenced on {n_silenced} module(s)", flush=True)

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False

    # ---- data ----
    ds = load_from_disk(str(Path(args.data_dir) / "xnli_tr"))
    train_raw = ds["train"].shuffle(seed=args.seed)
    if args.n_train and args.n_train < len(train_raw):
        train_raw = train_raw.select(range(args.n_train))
    val_raw = ds["validation"]
    if args.n_val and args.n_val < len(val_raw):
        val_raw = val_raw.select(range(args.n_val))

    def prepare(raw, tag):
        rows, dropped = [], 0
        for ex in raw:
            prompt = build_prompt(tokenizer, is_instruct, ex["premise"], ex["hypothesis"])
            enc = encode(tokenizer, prompt, L2LETTER[int(ex["label"])], args.max_length)
            if enc is None:
                dropped += 1
                continue
            rows.append(enc)
        print(f"=== {tag}: {len(rows)} usable, {dropped} dropped "
              f"(too long or boundary retokenisation)", flush=True)
        return rows

    train_rows = prepare(train_raw, "train")
    val_rows = prepare(val_raw, "validation")
    if not train_rows:
        raise RuntimeError("no usable training examples")

    # ---- validation letter accuracy ----
    # eval_loss on a single token is a poor stand-in for the thing being measured,
    # and this diagnostic lives or dies on whether each arm reached its CEILING: a
    # gap between arms means nothing if either one was still climbing. Logging
    # accuracy every eval_steps turns the run into a learning curve, so "cannot"
    # and "not yet" stay distinguishable.
    letter_ids = [tokenizer(lt, add_special_tokens=False)["input_ids"][0] for lt in ("A", "B", "C")]
    if len({*letter_ids}) != 3:
        raise RuntimeError(f"A/B/C must be distinct single tokens, got {letter_ids}")

    def preprocess_logits_for_metrics(logits, labels):
        """Reduce (B,T,V) logits to one predicted letter id per row.

        Without this the Trainer would accumulate the full vocabulary logits for
        every eval token and run out of memory.
        """
        pos = (labels != -100).int().argmax(dim=1)          # the single supervised index
        idx = (pos - 1).clamp(min=0)                        # logits that predict it
        rows = torch.arange(logits.size(0), device=logits.device)
        sub = logits[rows, idx][:, letter_ids]              # (B,3) -- restricted to A/B/C
        return torch.tensor(letter_ids, device=logits.device)[sub.argmax(dim=-1)]

    def compute_metrics(eval_pred):
        preds = np.asarray(eval_pred.predictions).reshape(-1)
        labels = np.asarray(eval_pred.label_ids)
        pos = (labels != -100).argmax(axis=1)
        gold = labels[np.arange(len(labels)), pos]
        return {"letter_accuracy": float((preds == gold).mean())}

    targs = TrainingArguments(
        output_dir=str(out),
        overwrite_output_dir=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=0.0,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=1,
        load_best_model_at_end=True,
        # Select on the quantity being compared, not on a one-token cross-entropy.
        metric_for_best_model="eval_letter_accuracy",
        greater_is_better=True,
        bf16=True,
        bf16_full_eval=True,
        gradient_checkpointing=True,
        dataloader_num_workers=2,
        report_to=[],
        disable_tqdm=True,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_rows,
        eval_dataset=val_rows,
        data_collator=PadCollator(tokenizer.pad_token_id),
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    )

    result = trainer.train()
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))

    metrics = dict(result.metrics)
    metrics.update(trainer.evaluate())

    # eval_xnli.py reads this to rebuild the exact stack: base -> merged alignment
    # -> this adapter. Without it the aligned arm would be scored on bare base.
    meta = {"base_model": args.base_model,
            "alignment_adapter": args.alignment_adapter,
            "n_train_used": len(train_rows),
            "n_val_used": len(val_rows),
            "max_length": args.max_length,
            "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
            "learning_rate": args.learning_rate,
            "effective_batch": args.batch_size * args.grad_accum,
            "epochs": args.epochs,
            "seed": args.seed,
            "metrics": {k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in metrics.items()}}
    with open(out / "finetune_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2), flush=True)
    print(f"=== saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
