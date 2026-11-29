"""
eval_perplexity_peft.py
=======================
Turkish held-out Wikipedia perplexity for a mid-align PEFT adapter (or the base
model). PEFT-aware variant of project/evaluation/eval_perplexity.py -- same
token-weighted PPL over `wiki_clean_heldout` with a bootstrap 95% CI and the
same min_tokens / shuffle logic, but loads base + PEFT adapter and disables the
vendored fork's contrastive branch (only_train_language_modeling=True) so
out.loss is the plain LM cross-entropy.

Generative check: has the alignment training preserved (or degraded) Turkish LM
quality, and does aligning at a deeper layer hurt generation more?

Usage:
    python scripts/eval_perplexity_peft.py --adapter_dir models/qwen25-1.5b-midalign-l21 \
        --data_dir ../project/data/datasets
    python scripts/eval_perplexity_peft.py --base_model Qwen/Qwen2.5-1.5B-Instruct ...
"""
import argparse, json, math
from pathlib import Path
import numpy as np, torch
from datasets import load_from_disk, DatasetDict
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--adapter_dir", default=None, help="PEFT adapter dir; omit for base-only")
ap.add_argument("--base_model", default=None, help="default: adapter_config base_model_name_or_path")
ap.add_argument("--data_dir", default=str(Path.home() / "project/data/datasets"))
ap.add_argument("--output_dir", default=str(Path.home() / "mid-align/results/perplexity"))
ap.add_argument("--wiki_dataset", default="wiki_clean_heldout")
ap.add_argument("--wiki_n", type=int, default=1000)
ap.add_argument("--min_tokens", type=int, default=256)
ap.add_argument("--max_length", type=int, default=1024)
ap.add_argument("--char_limit_guard", type=int, default=8000)
ap.add_argument("--n_bootstrap", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

OUT = Path(args.output_dir); OUT.mkdir(parents=True, exist_ok=True)
adapter_dir = Path(args.adapter_dir) if args.adapter_dir else None
device = "cuda" if torch.cuda.is_available() else "cpu"


def log(m): print(f"  {m}", flush=True)

if adapter_dir is not None:
    with open(adapter_dir / "adapter_config.json") as f:
        base_model = args.base_model or json.load(f)["base_model_name_or_path"]
    name = adapter_dir.name
else:
    if args.base_model is None:
        raise ValueError("base-only mode needs --base_model")
    base_model = args.base_model
    name = f"base_{base_model.split('/')[-1]}"

log(f"Loading {name}  (base={base_model})")
tokenizer = AutoTokenizer.from_pretrained(base_model)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

config = AutoConfig.from_pretrained(base_model)
for _k, _v in {"only_train_language_modeling": True, "only_train_contrastive": False,
               "additional_loss_layer": 0, "contrastive_loss_temperature": 0.1,
               "contrastive_loss_weight": 1.0, "distance_function": "cosine",
               "contrastive_pooling_type": "mean", "unidirectional_contrastive_loss": False,
               "inject_Ws": False, "alignment_matrices_path": None, "apply_inverse": False}.items():
    setattr(config, _k, _v)
model = AutoModelForCausalLM.from_pretrained(
    base_model, config=config, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
if adapter_dir is not None:
    model = PeftModel.from_pretrained(model, str(adapter_dir))
model.eval(); model.config.use_cache = False

# ---- data (mirrors eval_perplexity.py) ----
ds = load_from_disk(str(Path(args.data_dir) / args.wiki_dataset))
if isinstance(ds, DatasetDict):
    ds = ds["train"]
ds = ds.shuffle(seed=args.seed)
log(f"Pool: {len(ds)} articles; scanning for {args.wiki_n} with >= {args.min_tokens} tokens")

total_loss, total_tokens, article_losses, kept_ppls = 0.0, 0, [], []
n_scanned = n_short = 0
for ex in ds:
    n_scanned += 1
    text = ex["text"]
    if not text.strip():
        continue
    enc = tokenizer(text[:args.char_limit_guard], return_tensors="pt",
                    truncation=True, max_length=args.max_length).to(device)
    if enc["input_ids"].shape[1] < args.min_tokens:
        n_short += 1
        continue
    with torch.no_grad():
        loss = model(**enc, labels=enc["input_ids"]).loss.item()
    nt = enc["input_ids"].shape[1] - 1
    total_loss += loss * nt; total_tokens += nt
    article_losses.append((loss, nt)); kept_ppls.append(math.exp(loss))
    if len(article_losses) >= args.wiki_n:
        break

ppl = math.exp(total_loss / total_tokens) if total_tokens else float("inf")

# bootstrap 95% CI (token-weighted, same as eval_perplexity.py)
rng = np.random.default_rng(args.seed)
losses = np.array([l for l, _ in article_losses]); ntoks = np.array([n for _, n in article_losses])
boot = np.empty(args.n_bootstrap)
for i in range(args.n_bootstrap):
    idx = rng.integers(0, len(losses), size=len(losses))
    boot[i] = math.exp((losses[idx] * ntoks[idx]).sum() / ntoks[idx].sum())
ci_lo, ci_hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))

results = {"name": name, "base_model": base_model, "adapter": str(adapter_dir) if adapter_dir else None,
           "n_articles": len(article_losses), "perplexity": round(ppl, 2),
           "ppl_ci_95": [round(ci_lo, 2), round(ci_hi, 2)],
           "ppl_median": round(float(np.median(kept_ppls)), 2)}
out_path = OUT / f"{name}_ppl.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
log(f"Turkish PPL = {ppl:.2f}  95% CI [{ci_lo:.2f}, {ci_hi:.2f}]  (n={len(article_losses)})")
log(f"Saved -> {out_path}")
