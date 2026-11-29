"""
train_lora_align.py
====================
LoRA-scoped alignment training: for a chosen alignment depth k (hidden_states[k],
the same "Lk" naming as train_head.py -- e.g. k=18 means hidden_states[18]), LoRA
adapters are injected into every transformer block 0..k-1 (blocks 1..k in
1-indexed terms) -- exactly the blocks that receive gradient from an alignment
loss read at hidden_states[k]. Blocks k..N-1 are never touched: no LoRA, and
never run during training -- the forward exits right after block k-1 via a
forward_hook + control-flow exception (same early-exit trick as train_head.py's
StopForward, except here it fires WITH grad enabled, since LoRA params inside
blocks 0..k-1 need gradients to flow back to them).

Base weights (everywhere, including inside LoRA-adapted blocks) stay frozen;
only the LoRA A/B matrices train. Each LoRALinear can be disabled (scaling=0,
via .set_enabled(False)) to reproduce the frozen base's output exactly -- so a
downstream eval can toggle "retrieval mode" (adapters on) vs "generative mode"
(adapters off, byte-identical to the frozen checkpoint).

Loss/hparams mirror train_alternating.py's production run (same values used by
train_head.py): temperature=0.07, parallel_bs=64, lr=1e-5, warmup_ratio=0.03,
weight_decay=0.1, max_grad_norm=1.0, epochs=1.2 (matches the pair count
alternating-final's align phase actually consumed).

LoRA config (not specified in the experiment brief; standard defaults used):
r=16, alpha=32, dropout=0.05, target=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]
(QLoRA-style "all linear layers" scope). B is zero-initialized, so LoRA is a
no-op at step 0 (output identical to the frozen base until training moves it).
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

TARGET_MODULES = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(Path.home() / "project/models/qwen3-1.7b-tr-cpt"))
    parser.add_argument("--parallel_data_dir",
                         default=str(Path.home() / "project/data/datasets/nllb_align_en_tr_200k_2k_2k"))
    parser.add_argument("--output_dir",
                         default=str(Path.home() / "project/models/qwen3-1.7b-lora-align-l18"))
    parser.add_argument("--align_layer", type=int, default=18,
                         help="hidden_states index the alignment loss reads (Lk naming); "
                              "LoRA is injected into blocks 0..align_layer-1 (0-indexed), "
                              "i.e. blocks 1..align_layer in 1-indexed terms")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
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


# ─────────────────────────────────────────────
# LoRA
# ─────────────────────────────────────────────
class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a trainable low-rank delta. B is
    zero-initialized so the wrapped module is a no-op until trained -- output
    is identical to the base linear at step 0. .set_enabled(False) drops the
    delta entirely, reproducing the frozen base exactly (for generative eval)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        device, dtype = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self._enabled = True

    def set_enabled(self, enabled: bool):
        self._enabled = enabled

    def forward(self, x):
        out = self.base(x)
        if self._enabled and self.r > 0:
            out = out + (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return out


def inject_lora(layer, r, alpha, dropout):
    """Replaces each target linear inside a decoder layer with a LoRALinear.
    Returns the list of injected modules (for optimizer / save / enable-toggle)."""
    injected = []
    for path in TARGET_MODULES:
        *parents, attr = path.split(".")
        parent = layer
        for p in parents:
            parent = getattr(parent, p)
        original = getattr(parent, attr)
        wrapped = LoRALinear(original, r, alpha, dropout)
        setattr(parent, attr, wrapped)
        injected.append((f"{path}", wrapped))
    return injected


def set_all_enabled(lora_modules, enabled):
    for _, module in lora_modules:
        module.set_enabled(enabled)


# ─────────────────────────────────────────────
# POOLING / LOSS (identical to train_head.py / train_alternating.py)
# ─────────────────────────────────────────────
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


# ─────────────────────────────────────────────
# EARLY-EXIT CAPTURE (grad-enabled, unlike train_head.py's no_grad version --
# blocks 0..k-1 contain trainable LoRA params, so the graph must stay live)
# ─────────────────────────────────────────────
class CaptureAndStop(Exception):
    pass


class OutputCapture:
    """forward_hook on layers[k-1]: grabs its output (== hidden_states[k]) and
    aborts the rest of the block loop, so layers[k:] never run."""

    def __init__(self, layer):
        self.captured = None
        self.handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.captured = output
        raise CaptureAndStop()

    def remove(self):
        self.handle.remove()


def hidden_at_k(model, capture, input_ids, attention_mask):
    try:
        model.model(input_ids=input_ids, attention_mask=attention_mask,
                     use_cache=False, output_hidden_states=False)
    except CaptureAndStop:
        pass
    return capture.captured


def alignment_loss(model, capture, batch, temperature):
    en_hidden = hidden_at_k(model, capture, batch["en_input_ids"], batch["en_attention_mask"])
    tr_hidden = hidden_at_k(model, capture, batch["tr_input_ids"], batch["tr_attention_mask"])
    return symmetric_info_nce(
        en_hidden, tr_hidden, batch["en_attention_mask"], batch["tr_attention_mask"], temperature
    )


@torch.no_grad()
def evaluate(model, capture, dataloader, temperature, device):
    # Dropout submodules inside LoRALinear were attached after model.eval()
    # ran once at load time, so they default to (and normally stay in)
    # training mode -- toggle them off for the duration of this check so
    # validation loss reflects the model deterministically, then restore.
    model.eval()
    losses = []
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        losses.append(alignment_loss(model, capture, batch, temperature).item())
    model.train()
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
    if not (1 <= args.align_layer <= num_layers):
        raise ValueError(f"--align_layer must be in [1, {num_layers}], got {args.align_layer}")

    lora_modules = []
    for i in range(args.align_layer):  # blocks 0..align_layer-1 (0-indexed) = blocks 1..align_layer (1-indexed)
        lora_modules.extend(inject_lora(model.model.layers[i], args.lora_r, args.lora_alpha, args.lora_dropout))

    capture = OutputCapture(model.model.layers[args.align_layer - 1])

    lora_params = [p for _, m in lora_modules for p in (m.lora_A, m.lora_B)]
    decay = [p for p in lora_params if p.ndim >= 2]
    no_decay = [p for p in lora_params if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
    )
    n_trainable = sum(p.numel() for p in lora_params)

    steps_per_epoch = math.ceil(n_train_pairs / (args.parallel_batch_size * args.grad_accum))
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    train_batches = repeat_dataloader(train_dl)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def save_lora(subdir=None):
        path = output_dir / subdir if subdir else output_dir
        path.mkdir(parents=True, exist_ok=True)
        state = {name: {"lora_A": m.lora_A.detach().cpu(), "lora_B": m.lora_B.detach().cpu()}
                 for name, m in lora_modules}
        torch.save(state, path / "lora.pt")
        meta = {
            "base_model": args.model,
            "align_layer": args.align_layer,
            "lora_blocks": f"0..{args.align_layer - 1} (0-indexed) == blocks 1..{args.align_layer} (1-indexed)",
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": TARGET_MODULES,
            "trainable_params": n_trainable,
            "temperature": args.temperature,
            "parallel_batch_size": args.parallel_batch_size,
            "negatives": args.parallel_batch_size,
            "trained_steps": step,
            "total_steps": total_steps,
        }
        with open(path / "lora_config.json", "w") as f:
            json.dump(meta, f, indent=2)

    print(
        f"LoRA-scoped alignment training: base={args.model} (FROZEN base weights)\n"
        f"align_layer={args.align_layer} (hidden_states[{args.align_layer}]) "
        f"LoRA on blocks 0..{args.align_layer - 1} ({len(lora_modules)} modules, "
        f"r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout}, "
        f"{n_trainable:,} trainable params) temperature={args.temperature}\n"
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
            loss = alignment_loss(model, capture, batch, args.temperature)
            (loss / args.grad_accum).backward()
            update_loss += loss.detach().item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(lora_params, args.max_grad_norm)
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
            val_loss = evaluate(model, capture, val_dl, args.temperature, device)
            print(f">> parallel validation symmetric InfoNCE={val_loss:.4f}", flush=True)

        if step % args.save_steps == 0:
            save_lora("latest")

    if not args.skip_final_eval:
        final_val = evaluate(model, capture, val_dl, args.temperature, device)
        print(f"FINAL parallel validation symmetric InfoNCE={final_val:.4f}", flush=True)

    capture.remove()
    save_lora()
    print(f"Saved LoRA adapter -> {output_dir}", flush=True)


if __name__ == "__main__":
    main()
