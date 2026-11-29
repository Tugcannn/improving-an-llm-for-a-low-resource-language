"""
train_head.py
==============
Retrieval-head training: the full continued-pretraining base model stays
completely FROZEN; the only trainable parameters are a warm-started copy of
one decoder layer (default: L18, i.e. model.model.layers[17], the layer that
produces hidden_states[18] -- the validated peak retrieval layer). The head is
a side branch, not spliced into the main stack, so the base's generative
output (L28 -> LM head) is byte-identical to the frozen checkpoint.

The head's true input -- hidden_states after layer head_source_layer-1, with
the exact causal mask / rotary position_embeddings Qwen3 would build for that
position -- is captured via a forward_pre_hook on the ORIGINAL layer during a
no_grad frozen pass (which early-exits right before that layer executes, via
a control-flow exception, so layers beyond it never run). This avoids hand-
reconstructing Qwen3's mask/rotary internals, which are version-sensitive.

Loss/hparams intentionally mirror train_alternating.py's actual production run
(temperature=0.07, parallel_bs=64, lr=1e-5, warmup_ratio=0.03, weight_decay=0.1,
max_grad_norm=1.0) -- the only variable being isolated is head-only+parallel-only
vs. full-model alternating training. Default epochs=1.2 matches the number of
parallel pairs alternating-final's align phase actually consumed (240,320 pairs
over the 200k-pair train set, per its training log).

Single-GPU only (matches the rest of this project's decoder-only training code).
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(Path.home() / "project/models/qwen3-1.7b-tr-cpt"))
    parser.add_argument("--parallel_data_dir",
                         default=str(Path.home() / "project/data/datasets/nllb_align_en_tr_200k_2k_2k"))
    parser.add_argument("--output_dir",
                         default=str(Path.home() / "project/models/qwen3-1.7b-retrieval-head-l18"))
    parser.add_argument("--head_source_layer", type=int, default=17,
                         help="0-indexed decoder layer copied as the trainable head; "
                              "17 -> hidden_states[18] (L18, the validated peak layer)")
    parser.add_argument("--parallel_batch_size", type=int, default=64)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=1.2,
                         help="passes over the parallel train set; 1.2 matches the pair "
                              "count alternating-final's align phase actually consumed")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_final_eval", action="store_true")
    return parser.parse_args()


def masked_mean_pool(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


def symmetric_info_nce(en_hidden, tr_hidden, en_mask, tr_mask, temperature):
    en_embeddings = F.normalize(masked_mean_pool(en_hidden, en_mask).float(), p=2, dim=-1)
    tr_embeddings = F.normalize(masked_mean_pool(tr_hidden, tr_mask).float(), p=2, dim=-1)
    logits = en_embeddings @ tr_embeddings.transpose(0, 1) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels)
    )


def build_loaders(args, tokenizer, generator):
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
            "en_input_ids": en_ids, "en_attention_mask": en_mask,
            "tr_input_ids": tr_ids, "tr_attention_mask": tr_mask,
        }

    common = {"num_workers": args.num_workers, "pin_memory": True}
    train_dl = DataLoader(
        parallel_ds["train"], batch_size=args.parallel_batch_size, shuffle=True,
        drop_last=True, collate_fn=parallel_collate, generator=generator, **common
    )
    val_dl = DataLoader(
        parallel_ds["validation"], batch_size=args.parallel_batch_size, shuffle=False,
        collate_fn=parallel_collate, **common
    )
    return train_dl, val_dl, len(parallel_ds["train"])


def repeat_dataloader(dataloader):
    while True:
        yield from dataloader


class StopForward(Exception):
    """Raised from the capture hook to abort the frozen forward right before the
    head-source layer executes -- layers beyond it never run in the no_grad pass."""


class LayerInputCapture:
    """Captures the exact (hidden_states, attention_mask, position_ids,
    position_embeddings) the ORIGINAL layer receives, via a forward_pre_hook.
    Avoids hand-reconstructing Qwen3's causal mask / rotary embeddings, which
    are version-sensitive internals -- and early-exits the forward for speed."""

    def __init__(self, layer):
        self.captured = None
        self.handle = layer.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        hidden_states = args[0] if args else kwargs["hidden_states"]
        self.captured = {
            "hidden_states": hidden_states,
            "attention_mask": kwargs.get("attention_mask"),
            "position_ids": kwargs.get("position_ids"),
            "position_embeddings": kwargs.get("position_embeddings"),
        }
        raise StopForward()

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def frozen_head_input(model, capture, input_ids, attention_mask):
    """Runs the frozen base up to (not including) the head-source layer and
    returns exactly what that layer would have received (detached)."""
    try:
        model.model(input_ids=input_ids, attention_mask=attention_mask,
                     use_cache=False, output_hidden_states=False)
    except StopForward:
        pass
    c = capture.captured
    return {
        "hidden_states": c["hidden_states"].detach(),
        "attention_mask": c["attention_mask"],
        "position_ids": c["position_ids"],
        "position_embeddings": c["position_embeddings"],
    }


def head_forward(head, frozen_inputs):
    return head(
        frozen_inputs["hidden_states"],
        attention_mask=frozen_inputs["attention_mask"],
        position_ids=frozen_inputs["position_ids"],
        position_embeddings=frozen_inputs["position_embeddings"],
        use_cache=False,
    )


def alignment_loss(model, head, capture, batch, temperature):
    en_frozen = frozen_head_input(model, capture, batch["en_input_ids"], batch["en_attention_mask"])
    en_hidden = head_forward(head, en_frozen)
    tr_frozen = frozen_head_input(model, capture, batch["tr_input_ids"], batch["tr_attention_mask"])
    tr_hidden = head_forward(head, tr_frozen)
    return symmetric_info_nce(
        en_hidden, tr_hidden, batch["en_attention_mask"], batch["tr_attention_mask"], temperature
    )


@torch.no_grad()
def evaluate(model, head, capture, dataloader, temperature, device):
    head.eval()
    losses = []
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        losses.append(alignment_loss(model, head, capture, batch, temperature).item())
    head.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    generator = torch.Generator().manual_seed(args.seed)
    train_dl, val_dl, n_train_pairs = build_loaders(args, tokenizer, generator)

    print(f"Loading frozen base: {args.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", use_cache=False
    ).to(device)
    model.config.use_cache = False
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    num_layers = model.config.num_hidden_layers
    if not (0 <= args.head_source_layer < num_layers):
        raise ValueError(f"--head_source_layer must be in [0, {num_layers}), got {args.head_source_layer}")

    base_layer = model.model.layers[args.head_source_layer]
    head = copy.deepcopy(base_layer).to(device)
    for p in head.parameters():
        p.requires_grad_(True)
    head.train()

    capture = LayerInputCapture(base_layer)

    decay, no_decay = [], []
    for _, p in head.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )

    steps_per_epoch = math.ceil(n_train_pairs / (args.parallel_batch_size * args.grad_accum))
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    train_batches = repeat_dataloader(train_dl)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def save_head(subdir=None):
        path = output_dir / subdir if subdir else output_dir
        path.mkdir(parents=True, exist_ok=True)
        torch.save(head.state_dict(), path / "head.pt")
        meta = {
            "base_model": args.model,
            "head_source_layer": args.head_source_layer,
            "hidden_states_index": args.head_source_layer + 1,
            "head_input_hidden_states_index": args.head_source_layer,
            "temperature": args.temperature,
            "parallel_batch_size": args.parallel_batch_size,
            "negatives": args.parallel_batch_size,
            "trained_steps": step,
            "total_steps": total_steps,
        }
        with open(path / "head_config.json", "w") as f:
            json.dump(meta, f, indent=2)

    print(
        f"Head-only alignment training: base={args.model} (FROZEN)\n"
        f"head_source_layer={args.head_source_layer} (copy of hidden_states[{args.head_source_layer + 1}], "
        f"input=hidden_states[{args.head_source_layer}]) temperature={args.temperature}\n"
        f"steps={total_steps} (epochs={args.epochs}, {n_train_pairs} pairs/epoch) "
        f"parallel_bs={args.parallel_batch_size} grad_accum={args.grad_accum} "
        f"negatives={args.parallel_batch_size} lr={args.lr}",
        flush=True,
    )

    optimizer.zero_grad()
    step = 0
    running_loss, running_n = 0.0, 0
    started = time.time()
    while step < total_steps:
        update_loss = 0.0
        for _ in range(args.grad_accum):
            batch = next(train_batches)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = alignment_loss(model, head, capture, batch, args.temperature)
            (loss / args.grad_accum).backward()
            update_loss += loss.detach().item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        running_loss += update_loss
        running_n += 1

        if step % args.log_steps == 0:
            peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            print(
                f"step {step:>6}/{total_steps} align={running_loss / running_n:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} peak_vram={peak_vram:.1f}GiB "
                f"elapsed={time.time() - started:.0f}s",
                flush=True,
            )
            running_loss, running_n = 0.0, 0

        if step % args.eval_steps == 0:
            val_loss = evaluate(model, head, capture, val_dl, args.temperature, device)
            print(f">> parallel validation symmetric InfoNCE={val_loss:.4f}", flush=True)

        if step % args.save_steps == 0:
            save_head("latest")

    if not args.skip_final_eval:
        final_val = evaluate(model, head, capture, val_dl, args.temperature, device)
        print(f"FINAL parallel validation symmetric InfoNCE={final_val:.4f}", flush=True)

    capture.remove()
    save_head()
    print(f"Saved head -> {output_dir}", flush=True)


if __name__ == "__main__":
    main()
