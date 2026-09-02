"""
train_parallel_alternating.py
==============================
Alternating training on the RAW base model (Qwen3-1.7B-Base), full-parameter
fine-tune (single model, single optimizer -- no frozen base, no head/LoRA),
but unlike train_alternating.py/train_alternating_middle.py the "mono" phases
do NOT come from the separate Cosmos corpus: every phase of a cycle is derived
from ONE SHARED parallel-batch draw (nllb_align_en_tr), reused three ways:

    step 1 (mono_tr): that batch's TR side  -> standard causal-LM CE loss
    step 2 (mono_en): that batch's EN side  -> standard causal-LM CE loss
    step 3 (align)  : that batch's (EN,TR) pairing -> symmetric InfoNCE at
                       hidden_states[align_layer]

One optimizer step per phase (3 steps per cycle); the dataloader only advances
to a fresh batch once per full cycle. Single LR (cosine + warmup, shared across
all three phases, matching train_alternating.py's design) -- everything else
(temperature, batch size, weight decay, etc.) mirrors that script's production
run so the only real variable is the mono data source (parallel-pair sides
instead of the large monolingual Cosmos corpus) and the added explicit
English CE loss.

Usage:
    accelerate launch train_parallel_alternating.py --align_layer 18
    accelerate launch train_parallel_alternating.py --align_layer 28
"""

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument(
        "--parallel_data_dir",
        default=str(Path.home() / "project/data/datasets/nllb_align_en_tr_200k_2k_2k"),
    )
    parser.add_argument(
        "--output_dir",
        default=str(Path.home() / "project/models/qwen3-1.7b-parallel-alternating-l18"),
    )
    parser.add_argument("--align_layer", type=int, default=18,
                         help="hidden_states index the align step reads (Lk naming)")
    parser.add_argument("--batch_size", type=int, default=64,
                         help="parallel pairs per cycle; TR side feeds step1, EN side feeds "
                              "step2, the pairing feeds step3 -- one draw serves all three")
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=1.2,
                         help="passes over the parallel train set; 1.2 matches the pair count "
                              "convention used by train_head.py / train_lora_align.py")
    parser.add_argument("--max_steps", type=int, default=-1,
                         help="optimizer updates; >0 overrides epochs and must be divisible by 3")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--grad_checkpointing", type=int, default=1)
    parser.add_argument("--skip_final_eval", action="store_true")
    parser.add_argument("--skip_final_save", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def masked_mean_pool(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


def symmetric_info_nce(en_hidden, tr_hidden, en_mask, tr_mask, temperature=0.07):
    en_embeddings = F.normalize(masked_mean_pool(en_hidden, en_mask).float(), p=2, dim=-1)
    tr_embeddings = F.normalize(masked_mean_pool(tr_hidden, tr_mask).float(), p=2, dim=-1)
    logits = en_embeddings @ tr_embeddings.transpose(0, 1) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels)
    )


def build_loaders(args, tokenizer):
    parallel_files = {
        "train": str(Path(args.parallel_data_dir) / "train-00000.parquet"),
        "validation": str(Path(args.parallel_data_dir) / "validation-00000.parquet"),
    }
    parallel_ds = load_dataset("parquet", data_files=parallel_files)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id")

    def collate(rows):
        en = [torch.as_tensor(row["en_input_ids"], dtype=torch.long) for row in rows]
        tr = [torch.as_tensor(row["tr_input_ids"], dtype=torch.long) for row in rows]
        en_ids = pad_sequence(en, batch_first=True, padding_value=pad_id)
        tr_ids = pad_sequence(tr, batch_first=True, padding_value=pad_id)
        en_mask = torch.zeros_like(en_ids)
        tr_mask = torch.zeros_like(tr_ids)
        for index, tokens in enumerate(en):
            en_mask[index, : tokens.numel()] = 1
        for index, tokens in enumerate(tr):
            tr_mask[index, : tokens.numel()] = 1
        return {
            "en_input_ids": en_ids, "en_attention_mask": en_mask,
            "tr_input_ids": tr_ids, "tr_attention_mask": tr_mask,
        }

    generator = torch.Generator().manual_seed(args.seed)
    common = {"num_workers": args.num_workers, "pin_memory": True}
    train_dl = DataLoader(
        parallel_ds["train"], batch_size=args.batch_size, shuffle=True, drop_last=True,
        collate_fn=collate, generator=generator, **common
    )
    val_dl = DataLoader(
        parallel_ds["validation"], batch_size=args.batch_size, shuffle=False,
        collate_fn=collate, **common
    )
    return train_dl, val_dl, len(parallel_ds["train"])


def repeat_dataloader(dataloader):
    while True:
        yield from dataloader


def mono_loss(model, input_ids, attention_mask):
    """Standard causal-LM CE loss (includes the LM head), labels = input_ids."""
    return model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids).loss


def decoder_forward(model, input_ids, attention_mask):
    """Full decoder forward (skips the LM head), matches train_alternating.py's
    design -- no early-exit, hidden_states[align_layer] is simply indexed out."""
    decoder = model.model
    return decoder(
        input_ids=input_ids, attention_mask=attention_mask,
        output_hidden_states=True, use_cache=False, return_dict=True,
    )


def align_loss(model, batch, align_layer, temperature):
    en_output = decoder_forward(model, batch["en_input_ids"], batch["en_attention_mask"])
    tr_output = decoder_forward(model, batch["tr_input_ids"], batch["tr_attention_mask"])
    en_hidden = en_output.hidden_states[align_layer]
    tr_hidden = tr_output.hidden_states[align_layer]
    return symmetric_info_nce(
        en_hidden, tr_hidden, batch["en_attention_mask"], batch["tr_attention_mask"], temperature
    )


@torch.no_grad()
def evaluate(model, dataloader, align_layer, temperature, accelerator):
    model.eval()
    mono_tr_losses, mono_en_losses, align_losses = [], [], []
    for batch in dataloader:
        mono_tr_losses.append(mono_loss(model, batch["tr_input_ids"], batch["tr_attention_mask"]).item())
        mono_en_losses.append(mono_loss(model, batch["en_input_ids"], batch["en_attention_mask"]).item())
        align_losses.append(align_loss(model, batch, align_layer, temperature).item())
    model.train()
    return (sum(mono_tr_losses) / len(mono_tr_losses),
            sum(mono_en_losses) / len(mono_en_losses),
            sum(align_losses) / len(align_losses))


def main():
    args = parse_args()
    if args.grad_accum < 1 or args.epochs <= 0:
        raise ValueError("--grad_accum and --epochs must be positive")
    if args.max_steps == 0 or args.max_steps < -1:
        raise ValueError("--max_steps must be -1 (derive from epochs) or a positive integer")
    if args.max_steps > 0 and args.max_steps % 3:
        raise ValueError("--max_steps must be divisible by 3 to finish a complete cycle")
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive")
    set_seed(args.seed)
    accelerator = Accelerator()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_dl, val_dl, n_train_pairs = build_loaders(args, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_cache=False
    )
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    num_layers = model.config.num_hidden_layers
    if not (1 <= args.align_layer <= num_layers):
        raise ValueError(f"--align_layer must be in [1, {num_layers}], got {args.align_layer}")

    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim < 2 else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    prepared = accelerator.prepare(model, optimizer, train_dl, val_dl)
    model, optimizer, train_dl, val_dl = prepared
    if accelerator.num_processes != 1:
        raise RuntimeError(
            "This implementation supports one process; direct decoder forwards "
            "intentionally skip the memory-heavy LM head for the align phase."
        )

    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        cycles_per_epoch = math.ceil(n_train_pairs / args.batch_size)
        total_cycles = math.ceil(cycles_per_epoch * args.epochs)
        total_steps = total_cycles * 3
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    train_batches = repeat_dataloader(train_dl)
    phase_cycle = ("mono_tr", "mono_en", "align")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def save_model(path):
        accelerator.wait_for_everyone()
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(path, safe_serialization=True)
        tokenizer.save_pretrained(path)

    accelerator.print(
        f"Parallel-data alternating training: mono_tr -> mono_en -> align  [FULL FINE-TUNE]\n"
        f"model={args.model} align_layer={args.align_layer} temperature={args.temperature}\n"
        f"steps={total_steps} ({total_steps // 3} complete cycles, one shared batch draw per cycle) "
        f"batch_size={args.batch_size} lr={args.lr}\n"
        f"pairs/epoch={n_train_pairs}  epochs={args.epochs}"
    )

    model.train()
    optimizer.zero_grad()
    step = 0
    running = {"mono_tr": 0.0, "mono_en": 0.0, "align": 0.0,
               "mono_tr_n": 0, "mono_en_n": 0, "align_n": 0}
    started = time.time()
    while step < total_steps:
        cycle_index = step // 3
        if step % 3 == 0:
            current_batch = next(train_batches)  # one draw feeds all three phases this cycle
        phase = phase_cycle[step % 3]

        if phase == "mono_tr":
            loss = mono_loss(model, current_batch["tr_input_ids"], current_batch["tr_attention_mask"])
        elif phase == "mono_en":
            loss = mono_loss(model, current_batch["en_input_ids"], current_batch["en_attention_mask"])
        else:
            loss = align_loss(model, current_batch, args.align_layer, args.temperature)

        accelerator.backward(loss)
        accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        running[phase] += loss.detach().float().item()
        running[f"{phase}_n"] += 1

        if step % args.log_steps == 0:
            mono_tr_avg = running["mono_tr"] / max(running["mono_tr_n"], 1)
            mono_en_avg = running["mono_en"] / max(running["mono_en_n"], 1)
            align_avg = running["align"] / max(running["align_n"], 1)
            peak_vram = (
                torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            )
            accelerator.print(
                f"step {step:>6}/{total_steps} phase={phase:<8} "
                f"mono_tr={mono_tr_avg:.4f} mono_en={mono_en_avg:.4f} align={align_avg:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} peak_vram={peak_vram:.1f}GiB "
                f"elapsed={time.time()-started:.0f}s",
                flush=True,
            )
            running = {"mono_tr": 0.0, "mono_en": 0.0, "align": 0.0,
                       "mono_tr_n": 0, "mono_en_n": 0, "align_n": 0}

        if step % args.eval_steps == 0:
            val_mono_tr, val_mono_en, val_align = evaluate(
                model, val_dl, args.align_layer, args.temperature, accelerator
            )
            accelerator.print(
                f">> validation mono_tr={val_mono_tr:.4f} mono_en={val_mono_en:.4f} "
                f"align={val_align:.4f}", flush=True
            )

        if step % args.save_steps == 0:
            save_model(Path(args.output_dir) / "latest")

    if not args.skip_final_eval:
        val_mono_tr, val_mono_en, val_align = evaluate(
            model, val_dl, args.align_layer, args.temperature, accelerator
        )
        accelerator.print(
            f"FINAL validation mono_tr={val_mono_tr:.4f} mono_en={val_mono_en:.4f} align={val_align:.4f}"
        )
    if not args.skip_final_save:
        save_model(args.output_dir)
        accelerator.print(f"Saved final model -> {args.output_dir}")


if __name__ == "__main__":
    main()
