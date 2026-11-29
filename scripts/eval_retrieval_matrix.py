"""
eval_retrieval_matrix.py
========================
Measure ONE adapter (or base) at MULTIPLE layers -> a row of the
(train_layer x measure_layer) matrix. One forward per batch (output_hidden_states)
gives every measure layer at once. Reports Tatoeba margin-R@1 and FLORES xSIM++
per measure layer.

Usage:
    python scripts/eval_retrieval_matrix.py \
        --adapter_dir models/qwen25-1.5b-midalign-l21 \
        --measure_layers 14 21 28 --data_dir ../project/data/datasets
    # base row:
    python scripts/eval_retrieval_matrix.py \
        --base_model Qwen/Qwen2.5-1.5B-Instruct --measure_layers 14 21 28 ...
"""
import argparse, json, re
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--adapter_dir", default=None)
ap.add_argument("--base_model", default=None)
ap.add_argument("--measure_layers", type=int, nargs="+", default=[14, 21, 28])
ap.add_argument("--data_dir", default=str(Path.home() / "project/data/datasets"))
ap.add_argument("--output_dir", default=str(Path.home() / "mid-align/results/retrieval_matrix"))
ap.add_argument("--tatoeba_n", type=int, default=1000)
ap.add_argument("--flores_n", type=int, default=1012)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--max_length", type=int, default=1024)
ap.add_argument("--k", type=int, default=4)
args = ap.parse_args()

OUT = Path(args.output_dir); OUT.mkdir(parents=True, exist_ok=True)
adapter_dir = Path(args.adapter_dir) if args.adapter_dir else None
device = "cuda" if torch.cuda.is_available() else "cpu"


def log(m): print(f"  {m}", flush=True)

if adapter_dir is not None:
    with open(adapter_dir / "adapter_config.json") as f:
        base_model = args.base_model or json.load(f)["base_model_name_or_path"]
    m = re.search(r"-l(\d+)", adapter_dir.name)
    train_layer = int(m.group(1)) if m else None
    name = adapter_dir.name
else:
    base_model = args.base_model
    train_layer = None
    name = f"base_{base_model.split('/')[-1]}"

log(f"Model {name}  train_layer={train_layer}  measure={args.measure_layers}")

tokenizer = AutoTokenizer.from_pretrained(base_model)
config = AutoConfig.from_pretrained(base_model)
for _k, _v in {"only_train_language_modeling": True, "only_train_contrastive": False,
               "additional_loss_layer": max(args.measure_layers), "contrastive_loss_temperature": 0.1,
               "contrastive_loss_weight": 1.0, "distance_function": "cosine",
               "contrastive_pooling_type": "mean", "unidirectional_contrastive_loss": False,
               "inject_Ws": False, "alignment_matrices_path": None, "apply_inverse": False}.items():
    setattr(config, _k, _v)
model = AutoModelForCausalLM.from_pretrained(
    base_model, config=config, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
if adapter_dir is not None:
    model = PeftModel.from_pretrained(model, str(adapter_dir))
model.eval(); model.config.use_cache = False


def mean_pool(h, mask):
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp_min(1.0)


@torch.no_grad()
def encode_multi(sentences, layers):
    acc = {L: [] for L in layers}
    for s in range(0, len(sentences), args.batch_size):
        enc = tokenizer(sentences[s:s + args.batch_size], padding=True, truncation=True,
                        max_length=args.max_length, return_tensors="pt").to(device)
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                    output_hidden_states=True, use_cache=False)
        for L in layers:
            pooled = mean_pool(out.hidden_states[L], enc["attention_mask"])
            acc[L].append(F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy())
    return {L: np.vstack(v) for L, v in acc.items()}


def margin_r1(a, b, k):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    sim = a @ b.T
    kb = np.partition(sim, -k, axis=1)[:, -k:].mean(1)
    ka = np.partition(sim, -k, axis=0)[-k:, :].mean(0)
    mg = 2 * sim / (kb[:, None] + ka[None, :] + 1e-9)
    n = len(a)
    return round(float((np.sum(np.argmax(mg, 1) == np.arange(n)) + np.sum(np.argmax(mg, 0) == np.arange(n))) / (2 * n)), 4)


# encode both datasets once at all measure layers
tat = load_from_disk(str(Path(args.data_dir) / "tatoeba_en_tr"))["test"]
if args.tatoeba_n < len(tat): tat = tat.select(range(args.tatoeba_n))
tat_en = encode_multi(tat["sentence2"], args.measure_layers)
tat_tr = encode_multi(tat["sentence1"], args.measure_layers)

fl = load_from_disk(str(Path(args.data_dir) / "flores_plus_en_tr"))
fen = encode_multi(fl["en"]["text"][:args.flores_n], args.measure_layers)
ftr = encode_multi(fl["tr"]["text"][:args.flores_n], args.measure_layers)

row = {"name": name, "train_layer": train_layer, "measure": {}}
for L in args.measure_layers:
    row["measure"][str(L)] = {
        "tatoeba_margin_R@1": margin_r1(tat_en[L], tat_tr[L], args.k),
        "flores_xsim++_R@1": margin_r1(fen[L], ftr[L], args.k),
    }
    log(f"  measure@{L}: Tatoeba={row['measure'][str(L)]['tatoeba_margin_R@1']}  "
        f"FLORES={row['measure'][str(L)]['flores_xsim++_R@1']}")

out_path = OUT / f"{name}_matrix.json"
with open(out_path, "w") as f:
    json.dump(row, f, indent=2)
log(f"Saved -> {out_path}")
