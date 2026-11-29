"""
train.py
========
Full continued-pretraining of Qwen3-8B-Base on the 500M-token Turkish set
(cosmos_tr_lm_packed1024_split), custom Accelerate + FSDP loop.

Causal LM, next-token cross-entropy. Data is pre-packed into fixed 1024-token
blocks (zero padding), so the collator just stacks input_ids; labels = input_ids
(the model shifts internally).

Launch (multi-GPU, FSDP) — see scripts/train_cosmos.sh:
    accelerate launch --config_file train/accelerate_fsdp.yaml --num_processes 4 \
        train/train.py --data_dir .../cosmos_tr_lm_packed1024_split ...
"""
import argparse, math, os, time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          get_cosine_schedule_with_warmup)
from accelerate import Accelerator
from accelerate.utils import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B-Base")
    p.add_argument("--data_dir", default=str(Path.home() / "project/data/datasets/cosmos_tr_lm_packed1024_split"))
    p.add_argument("--output_dir", default=str(Path.home() / "project/models/qwen3-8b-tr-cpt"))
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--per_device_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1, help="overrides epochs if > 0")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--min_lr_ratio", type=float, default=0.1, help="cosine floor as fraction of lr")
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--log_steps", type=int, default=10)
    p.add_argument("--eval_steps", type=int, default=250)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--grad_checkpointing", type=int, default=1, help="1=on (mem-saving), 0=off (faster, needs more VRAM)")
    p.add_argument("--resume_from", default=None, help="path to an accelerate state checkpoint dir")
    return p.parse_args()


def build_loaders(args, tokenizer):
    files = {"train": str(Path(args.data_dir) / "train-00000.parquet")}
    val_p = Path(args.data_dir) / "val-00000.parquet"
    if val_p.exists():
        files["validation"] = str(val_p)
    ds = load_dataset("parquet", data_files=files)
    ds = ds.with_format("torch", columns=["input_ids"])

    def collate(batch):
        ids = torch.stack([b["input_ids"].long() for b in batch])     # (B, seq_len)
        return {"input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "labels": ids.clone()}

    g = torch.Generator()
    g.manual_seed(args.seed)                  # reproducible shuffle order, independent of intervening RNG
    train_dl = DataLoader(ds["train"], batch_size=args.per_device_batch_size,
                          shuffle=True, collate_fn=collate, generator=g,
                          num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_dl = None
    if "validation" in ds:
        val_dl = DataLoader(ds["validation"], batch_size=args.per_device_batch_size,
                            shuffle=False, collate_fn=collate,
                            num_workers=args.num_workers, pin_memory=True)
    return train_dl, val_dl


@torch.no_grad()
def evaluate(model, val_dl, accelerator):
    if val_dl is None:
        return None
    model.eval()
    losses = []
    for batch in val_dl:
        out = model(**batch)
        losses.append(accelerator.gather_for_metrics(out.loss.repeat(batch["input_ids"].size(0))))
    model.train()
    loss = torch.cat(losses).mean()
    return loss.item(), math.exp(min(loss.item(), 20))


def main():
    args = parse_args()
    set_seed(args.seed)
    accelerator = Accelerator(gradient_accumulation_steps=args.grad_accum)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_dl, val_dl = build_loaders(args, tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_cache=False)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()   # slower but big activation-memory savings
    model.config.use_cache = False

    # decoupled weight decay: no decay on biases / norms
    decay, no_decay = [], []
    for n, pm in model.named_parameters():
        if not pm.requires_grad:
            continue
        (no_decay if pm.ndim < 2 else decay).append(pm)
    optim = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    # prepare FIRST so len(train_dl) reflects the per-process (sharded) batch count
    model, optim, train_dl = accelerator.prepare(model, optim, train_dl)
    if val_dl is not None:
        val_dl = accelerator.prepare(val_dl)

    # schedule sized on the sharded dataloader; stepped manually on optimizer steps only
    steps_per_epoch = math.ceil(len(train_dl) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    sched = get_cosine_schedule_with_warmup(optim, warmup_steps, total_steps)

    if args.resume_from:
        accelerator.load_state(args.resume_from)
        accelerator.print(f"Resumed from {args.resume_from}")

    tokens_per_step = (args.per_device_batch_size * args.grad_accum *
                       accelerator.num_processes * args.seq_len)
    accelerator.print(
        f"\n{'='*60}\n  {args.model} continued-pretrain (Turkish, Cosmos)\n{'='*60}\n"
        f"  processes={accelerator.num_processes}  per_dev_bs={args.per_device_batch_size}  "
        f"grad_accum={args.grad_accum}\n"
        f"  effective batch = {args.per_device_batch_size*args.grad_accum*accelerator.num_processes} seqs "
        f"= {tokens_per_step:,} tokens/step\n"
        f"  total_steps={total_steps}  warmup={warmup_steps}  lr={args.lr}  "
        f"~{total_steps*tokens_per_step/1e6:.0f}M tokens\n", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)

    def save_model(out_dir):
        # model-only checkpoint in bf16 safetensors (~16GB) — no optimizer state
        # (optimizer ckpt would be ~59GB and won't fit the ~100GB home quota).
        accelerator.wait_for_everyone()
        sd = accelerator.get_state_dict(model)                  # FULL_STATE_DICT gathered to main
        if accelerator.is_main_process:
            sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
            os.makedirs(out_dir, exist_ok=True)
            accelerator.unwrap_model(model).save_pretrained(
                out_dir, state_dict=sd, safe_serialization=True)
            tokenizer.save_pretrained(out_dir)
        accelerator.wait_for_everyone()

    model.train()
    step = 0
    t0 = time.time()
    running = 0.0
    done = False
    epoch = 0
    while not done:
        for batch in train_dl:
            with accelerator.accumulate(model):
                out = model(**batch)
                loss = out.loss
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optim.step()
                optim.zero_grad()
                if accelerator.sync_gradients:   # scheduler is NOT accelerate-wrapped -> step per optimizer step
                    sched.step()
            running += loss.detach().float()

            if accelerator.sync_gradients:
                step += 1
                if step % args.log_steps == 0:
                    avg = accelerator.gather(running).mean().item() / (args.log_steps * args.grad_accum)
                    dt = time.time() - t0
                    tps = args.log_steps * tokens_per_step / dt
                    accelerator.print(
                        f"  step {step:>6}/{total_steps}  loss {avg:.4f}  ppl {math.exp(min(avg,20)):.2f}  "
                        f"lr {sched.get_last_lr()[0]:.2e}  {tps/1e3:.1f}K tok/s", flush=True)
                    running = 0.0
                    t0 = time.time()

                if step % args.eval_steps == 0 and val_dl is not None:
                    ev = evaluate(model, val_dl, accelerator)
                    if ev:
                        accelerator.print(f"  >> eval @ {step}: loss {ev[0]:.4f}  ppl {ev[1]:.2f}", flush=True)
                    t0 = time.time()

                if step % args.save_steps == 0:
                    latest = Path(args.output_dir) / "latest"   # rolling, overwritten (crash insurance)
                    save_model(latest)
                    accelerator.print(f"  >> saved model (bf16) -> {latest}", flush=True)
                    t0 = time.time()

                if step >= total_steps:
                    done = True
                    break
        epoch += 1
        if args.max_steps <= 0 and epoch >= math.ceil(args.epochs):
            done = True

    # final eval + save a normal HF checkpoint (FULL_STATE_DICT in fsdp config)
    if val_dl is not None:
        ev = evaluate(model, val_dl, accelerator)
        if ev:
            accelerator.print(f"\n  FINAL eval: loss {ev[0]:.4f}  ppl {ev[1]:.2f}", flush=True)

    save_model(args.output_dir)
    accelerator.print(f"\n  Saved final model (bf16) -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
