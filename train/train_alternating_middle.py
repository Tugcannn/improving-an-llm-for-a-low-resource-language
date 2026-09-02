"""Paper-style alternating EN-TR alignment training — FIXED MIDDLE LAYER (N/2).

Identical to train_alternating.py except the alignment layer is not passed by the
user: it is fixed to the model's middle hidden state, index = num_hidden_layers // 2.
Rationale: keep the final layers free for causal-LM / generation (avoids the PPL
collapse seen when aligning on hidden_states[-1]) while still injecting cross-lingual
alignment into the representation, mid-stack.

The optimizer-update cycle is strictly:
    mono LM -> mono LM -> parallel symmetric InfoNCE

The parallel update is alignment-only: it has no causal-LM term and no lambda.
"""

import argparse
import math
import os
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
        "--mono_data_dir",
        default=str(Path.home() / "project/data/datasets/cosmos_tr_lm_packed1024_split"),
    )
    parser.add_argument(
        "--parallel_data_dir",
        default=str(Path.home() / "project/data/datasets/nllb_align_en_tr_200k_2k_2k"),
    )
    parser.add_argument(
        "--output_dir",
        default=str(Path.home() / "project/models/qwen3-1.7b-alternating-middle"),
    )
    parser.add_argument("--mono_batch_size", type=int, default=8)
    parser.add_argument("--parallel_batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument(
        "--align_grad_accum", type=int, default=-1,
        help="grad accumulation for align steps; -1 = same as --grad_accum. "
             "Decoupling it lets you keep mono effective batch fixed while controlling "
             "how many parallel pairs each align step consumes (= align_grad_accum * parallel_bs).",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument(
        "--max_steps", type=int, default=-1,
        help="optimizer updates; >0 overrides epochs and must be divisible by 3",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.07)
    # NOTE: no --alignment_layer here. The layer is fixed to num_hidden_layers // 2.
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--grad_checkpointing", type=int, default=1)
    parser.add_argument("--skip_final_eval", action="store_true")
    parser.add_argument("--skip_final_save", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def middle_layer_index(num_hidden_layers):
    """Fixed middle hidden-state index. hidden_states has num_hidden_layers+1 entries
    (0 = embeddings, 1..N = block outputs); N//2 selects the mid-stack block output."""
    return num_hidden_layers // 2


def masked_mean_pool(hidden_states, attention_mask):
    """Mean-pool only non-padding token representations."""
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


def symmetric_info_nce(en_hidden, tr_hidden, en_mask, tr_mask, temperature=0.07):
    if en_hidden.size(0) != tr_hidden.size(0):
        raise ValueError("English and Turkish batch sizes must match")
    if en_hidden.size(0) < 2:
        raise ValueError("InfoNCE requires at least two sentence pairs per batch")
    en_embeddings = F.normalize(masked_mean_pool(en_hidden, en_mask).float(), p=2, dim=-1)
    tr_embeddings = F.normalize(masked_mean_pool(tr_hidden, tr_mask).float(), p=2, dim=-1)
    logits = en_embeddings @ tr_embeddings.transpose(0, 1) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels)
    )


def build_loaders(args, tokenizer):
    mono_files = {"train": str(Path(args.mono_data_dir) / "train-00000.parquet")}
    mono_val = Path(args.mono_data_dir) / "val-00000.parquet"
    if mono_val.exists():
        mono_files["validation"] = str(mono_val)
    mono_ds = load_dataset("parquet", data_files=mono_files)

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

    def mono_collate(rows):
        input_ids = torch.stack([torch.as_tensor(row["input_ids"], dtype=torch.long) for row in rows])
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": input_ids.clone()}

    def parallel_collate(rows):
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
            "en_input_ids": en_ids,
            "en_attention_mask": en_mask,
            "tr_input_ids": tr_ids,
            "tr_attention_mask": tr_mask,
        }

    generator = torch.Generator().manual_seed(args.seed)
    common = {"num_workers": args.num_workers, "pin_memory": True}
    mono_train = DataLoader(
        mono_ds["train"], batch_size=args.mono_batch_size, shuffle=True, drop_last=True,
        collate_fn=mono_collate, generator=generator, **common
    )
    mono_validation = None
    if "validation" in mono_ds:
        mono_validation = DataLoader(
            mono_ds["validation"], batch_size=args.mono_batch_size, shuffle=False,
            collate_fn=mono_collate, **common
        )
    parallel_train = DataLoader(
        parallel_ds["train"], batch_size=args.parallel_batch_size, shuffle=True, drop_last=True,
        collate_fn=parallel_collate, generator=generator, **common
    )
    parallel_validation = DataLoader(
        parallel_ds["validation"], batch_size=args.parallel_batch_size, shuffle=False,
        collate_fn=parallel_collate, **common
    )
    return mono_train, mono_validation, parallel_train, parallel_validation


def decoder_forward(model, input_ids, attention_mask):
    """Run Qwen's decoder without the LM head, avoiding unused vocabulary logits."""
    decoder = model.model
    return decoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )


def repeat_dataloader(dataloader):
    """Repeat epochs without caching batches in host memory."""
    while True:
        yield from dataloader


def alignment_loss(model, batch, layer_index, temperature):
    en_output = decoder_forward(model, batch["en_input_ids"], batch["en_attention_mask"])
    tr_output = decoder_forward(model, batch["tr_input_ids"], batch["tr_attention_mask"])
    try:
        en_hidden = en_output.hidden_states[layer_index]
        tr_hidden = tr_output.hidden_states[layer_index]
    except IndexError as error:
        raise ValueError(
            f"alignment layer index {layer_index} is invalid for {len(en_output.hidden_states)} hidden states"
        ) from error
    return symmetric_info_nce(
        en_hidden, tr_hidden, batch["en_attention_mask"], batch["tr_attention_mask"], temperature
    )


@torch.no_grad()
def evaluate_alignment(model, dataloader, layer_index, temperature, accelerator):
    model.eval()
    losses = []
    for batch in dataloader:
        loss = alignment_loss(model, batch, layer_index, temperature)
        repeated = loss.repeat(batch["en_input_ids"].size(0))
        losses.append(accelerator.gather_for_metrics(repeated))
    model.train()
    return torch.cat(losses).mean().item()


def main():
    args = parse_args()
    if args.grad_accum < 1 or args.epochs <= 0:
        raise ValueError("--grad_accum and --epochs must be positive")
    if args.max_steps == 0 or args.max_steps < -1:
        raise ValueError("--max_steps must be -1 (derive from epochs) or a positive integer")
    if args.max_steps > 0 and args.max_steps % 3:
        raise ValueError("--max_steps must be divisible by 3 to finish a complete mono/mono/align cycle")
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive")
    set_seed(args.seed)
    # Accumulation is handled explicitly per update so phases never mix gradients.
    accelerator = Accelerator()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    mono_dl, mono_val_dl, parallel_dl, parallel_val_dl = build_loaders(args, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_cache=False
    )
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    # Fixed middle layer, resolved from the model itself (N/2).
    num_layers = model.config.num_hidden_layers
    layer_index = middle_layer_index(num_layers)

    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim < 2 else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    prepared = accelerator.prepare(model, optimizer, mono_dl, parallel_dl, parallel_val_dl)
    model, optimizer, mono_dl, parallel_dl, parallel_val_dl = prepared
    if mono_val_dl is not None:
        mono_val_dl = accelerator.prepare(mono_val_dl)
    if accelerator.num_processes != 1:
        raise RuntimeError(
            "This Qwen decoder-only implementation currently supports one process; "
            "direct decoder forwards intentionally skip the memory-heavy LM head."
        )

    # One cycle consumes 2 * grad_accum monolingual micro-batches. Round up to
    # preserve complete 2:1 cycles; at most one partial cycle is repeated.
    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        cycles_per_epoch = math.ceil(len(mono_dl) / (2 * args.grad_accum))
        total_cycles = math.ceil(cycles_per_epoch * args.epochs)
        total_steps = total_cycles * 3
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    mono_batches = repeat_dataloader(mono_dl)
    parallel_batches = repeat_dataloader(parallel_dl)
    phase_cycle = ("mono", "mono", "align")
    align_accum = args.align_grad_accum if args.align_grad_accum > 0 else args.grad_accum

    os.makedirs(args.output_dir, exist_ok=True)

    def save_model(output_dir):
        accelerator.wait_for_everyone()
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(output_dir, safe_serialization=True)
        tokenizer.save_pretrained(output_dir)

    accelerator.print(
        f"Alternating training: mono -> mono -> align-only  [FIXED MIDDLE LAYER]\n"
        f"model={args.model} num_hidden_layers={num_layers} "
        f"align_layer=middle (hidden_states index={layer_index}) temperature={args.temperature}\n"
        f"steps={total_steps} ({total_steps // 3} complete cycles) "
        f"grad_accum={args.grad_accum} (align_grad_accum={align_accum}) lr={args.lr}\n"
        f"mono_bs={args.mono_batch_size} parallel_bs={args.parallel_batch_size}  "
        f"[mono eff batch={args.mono_batch_size * args.grad_accum}, "
        f"align negatives={args.parallel_batch_size}, "
        f"parallel pairs/align step={align_accum * args.parallel_batch_size}]"
    )

    model.train()
    optimizer.zero_grad()
    step = 0
    running = {"mono": 0.0, "align": 0.0, "mono_n": 0, "align_n": 0}
    started = time.time()
    while step < total_steps:
        phase = phase_cycle[step % 3]
        accum = args.grad_accum if phase == "mono" else align_accum
        update_loss = 0.0
        for _ in range(accum):
            if phase == "mono":
                batch = next(mono_batches)
                loss = model(**batch).loss
            else:
                batch = next(parallel_batches)
                loss = alignment_loss(model, batch, layer_index, args.temperature)
            accelerator.backward(loss / accum)
            update_loss += loss.detach().float().item() / accum

        accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        running[phase] += update_loss
        running[f"{phase}_n"] += 1

        if step % args.log_steps == 0:
            mono_avg = running["mono"] / max(running["mono_n"], 1)
            align_avg = running["align"] / max(running["align_n"], 1)
            peak_vram = (
                torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            )
            accelerator.print(
                f"step {step:>6}/{total_steps} phase={phase:<5} "
                f"lm={mono_avg:.4f} align={align_avg:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} peak_vram={peak_vram:.1f}GiB "
                f"elapsed={time.time()-started:.0f}s",
                flush=True,
            )
            running = {"mono": 0.0, "align": 0.0, "mono_n": 0, "align_n": 0}

        if step % args.eval_steps == 0:
            val_loss = evaluate_alignment(
                model, parallel_val_dl, layer_index, args.temperature, accelerator
            )
            accelerator.print(f">> parallel validation symmetric InfoNCE={val_loss:.4f}", flush=True)

        if step % args.save_steps == 0:
            save_model(Path(args.output_dir) / "latest")

    if not args.skip_final_eval:
        final_val = evaluate_alignment(model, parallel_val_dl, layer_index, args.temperature, accelerator)
        accelerator.print(f"FINAL parallel validation symmetric InfoNCE={final_val:.4f}")
    if not args.skip_final_save:
        save_model(args.output_dir)
        accelerator.print(f"Saved final model -> {args.output_dir}")


if __name__ == "__main__":
    main()
