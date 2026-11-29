"""
diag_grad_norms.py
===================
Diagnostic: on ONE real training batch, measure the LoRA-parameter gradient
norm produced by task_loss (LM) alone vs. contrastive_loss (alignment) alone,
BEFORE they are summed. This tests the hypothesis that in JointTrainer
(L = L_LM + lambda*L_align, single backward on the sum, then clipped to
max_grad_norm=1.0), the LM gradient dominates and drowns out the alignment
gradient -- explaining why joint retrieval barely beats base while alternate
training (separate steps, each independently clipped to norm 1.0) reaches
86-99% R@1.

Usage:
    python scripts/diag_grad_norms.py --align_layer 21 --lambda_weight 1.0 --temperature 1.5
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from peft import PeftModel, LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument("--align_layer", type=int, default=21)
ap.add_argument("--lambda_weight", type=float, default=1.0)
ap.add_argument("--temperature", type=float, default=1.5)
ap.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--lora_config", default=str(Path.home() / "mid-align/config/lora_config.json"))
ap.add_argument("--train_file", default=str(Path.home() / "mid-align/data/nllb_tr/train.json"))
ap.add_argument("--batch_size", type=int, default=16)
ap.add_argument("--block_size", type=int, default=512)
ap.add_argument("--adapter_dir", default=None, help="optional: load a TRAINED adapter instead of fresh LoRA init")
args = ap.parse_args()


def log(m): print(f"  {m}", flush=True)
def banner(t): print(f"\n{'-'*60}\n  {t}\n{'-'*60}", flush=True)


device = "cuda" if torch.cuda.is_available() else "cpu"
banner(f"Loading {args.base_model} (align_layer={args.align_layer}, "
       f"lambda={args.lambda_weight}, tau={args.temperature}) on {device}")

tokenizer = AutoTokenizer.from_pretrained(args.base_model)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

config = AutoConfig.from_pretrained(args.base_model)
for k, v in {
    "only_train_language_modeling": False, "only_train_contrastive": False,  # BOTH active (joint)
    "additional_loss_layer": args.align_layer, "contrastive_loss_temperature": args.temperature,
    "contrastive_loss_weight": args.lambda_weight, "distance_function": "cosine",
    "contrastive_pooling_type": "mean", "unidirectional_contrastive_loss": False,
    "inject_Ws": False, "alignment_matrices_path": None, "apply_inverse": False,
}.items():
    setattr(config, k, v)

model = AutoModelForCausalLM.from_pretrained(
    args.base_model, config=config, torch_dtype=torch.bfloat16, attn_implementation="eager",
).to(device)

if args.adapter_dir:
    log(f"Loading TRAINED adapter from {args.adapter_dir}")
    model = PeftModel.from_pretrained(model, args.adapter_dir, is_trainable=True)
else:
    log("Using FRESH (untrained) LoRA init -- matches step-0 of training")
    with open(args.lora_config) as f:
        lc = json.load(f)
    peft_config = LoraConfig(
        r=lc["lora_r"], lora_alpha=lc["lora_alpha"], lora_dropout=lc["lora_dropout"],
        target_modules=lc["lora_target_modules"], task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)

model.train()
model.print_trainable_parameters()

# Locate the underlying Qwen2ForCausalLM instance whose forward() actually runs
# the contrastive branch, so we can attach report_metrics there.
candidates = [model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)]
captured = {}
def report_metrics(**kwargs):
    captured.update(kwargs)
attached = []
for c in candidates:
    if c is not None:
        c.report_metrics = report_metrics
        attached.append(type(c).__name__)
log(f"report_metrics attached to: {attached}")

# ---- build ONE real training batch (mode-2: text=TR, parallel_0=EN, parallel_1=TR) ----
banner("Building one real training batch")
import copy
raw = []
with open(args.train_file) as f:
    for i, line in enumerate(f):
        if i >= args.batch_size:
            break
        raw.append(json.loads(line))

def tok(texts):
    return tokenizer(texts, truncation=True, max_length=args.block_size, padding=True, return_tensors="pt")

main_texts = [r["text"] for r in raw]          # TR (LM target)
par0_texts = [r["text_parallel_0"] for r in raw]  # EN
par1_texts = [r["text_parallel_1"] for r in raw]  # TR

enc_main = tok(main_texts)
enc_par0 = tok(par0_texts)
enc_par1 = tok(par1_texts)

batch = {
    "input_ids": enc_main["input_ids"].to(device),
    "attention_mask": enc_main["attention_mask"].to(device),
    "labels": enc_main["input_ids"].clone().to(device),
    "input_ids_parallel_0": enc_par0["input_ids"].to(device),
    "attention_mask_parallel_0": enc_par0["attention_mask"].to(device),
    "input_ids_parallel_1": enc_par1["input_ids"].to(device),
    "attention_mask_parallel_1": enc_par1["attention_mask"].to(device),
}
log(f"batch built: {len(raw)} examples, main seq_len={batch['input_ids'].shape[1]}")

# ---- forward pass (joint: both branches active) ----
banner("Forward pass")
out = model(**batch, use_cache=False, output_hidden_states=True)
if "task_loss" not in captured or "alignment_loss" not in captured:
    raise RuntimeError(f"report_metrics did not capture expected keys, got: {list(captured.keys())}")
task_loss = captured["task_loss"]
alignment_loss = captured["alignment_loss"]
log(f"task_loss (raw, before backward) = {task_loss.item():.4f}")
log(f"alignment_loss (raw, before backward) = {alignment_loss.item():.4f}")

lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
log(f"n trainable LoRA tensors: {len(lora_params)}")

def grad_vector_after_backward(loss_tensor, retain_graph):
    """Backward the given loss ALONE, return its gradient as one flat CPU
    float32 vector over all LoRA params (small: ~9.2M floats ~37MB), then
    clear .grad so the next backward starts clean. No extra forward pass
    needed -- avoids the OOM we hit trying to build a 3rd computation graph."""
    model.zero_grad(set_to_none=True)
    loss_tensor.backward(retain_graph=retain_graph)
    flat = torch.cat([
        (p.grad.detach().float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)).flatten()
        for p in lora_params
    ]).cpu()
    model.zero_grad(set_to_none=True)
    return flat

banner("Backward: task_loss ALONE")
g_lm = grad_vector_after_backward(task_loss, retain_graph=True)
lm_norm = g_lm.norm(2).item()
log(f"||g_LM||_2 over LoRA params = {lm_norm:.6f}")

banner("Backward: alignment_loss ALONE")
g_align = grad_vector_after_backward(alignment_loss, retain_graph=False)
align_norm = g_align.norm(2).item()
log(f"||g_align||_2 over LoRA params = {align_norm:.6f}")

banner("Cosine similarity between g_LM and g_align")
cos_sim = torch.dot(g_lm, g_align).item() / (lm_norm * align_norm + 1e-12)
log(f"cos(g_LM, g_align) = {cos_sim:.6f}")

banner("RESULTS")
ratio = lm_norm / max(align_norm, 1e-12)
if cos_sim < 0:
    verdict = "CONFLICT (c<0): gradients point in opposing directions -> PCGrad-style projection is meaningful here."
else:
    verdict = ("NO CONFLICT (c>=0): gradients do not oppose each other -> PCGrad's projection step would do nothing "
               "(nothing negative to project away). The problem is pure MAGNITUDE imbalance -> GradNorm-style "
               "rescaling (scale g_align up to match ||g_LM|| before summing) is the right tool, not PCGrad.")
print(f"""
  ||g_LM||                  = {lm_norm:.6f}
  ||g_align||                = {align_norm:.6f}
  ratio ||g_LM|| / ||g_align|| = {ratio:.2f}x
  cos(g_LM, g_align)         = {cos_sim:.6f}

  {verdict}
""", flush=True)
