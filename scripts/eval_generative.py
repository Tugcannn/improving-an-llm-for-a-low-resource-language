"""
eval_generative.py
==================
Generative-side evaluation for a mid-align PEFT adapter (or the base model).
Retrieval measures representation alignment; this measures whether the model
still GENERATES well after alignment training -- the "preservation" side of
mid-align's claim, and whether aligning at a deeper layer hurts generation more.

PEFT-aware: loads frozen base + adapter, disables the vendored fork's contrastive
branch (only_train_language_modeling=True) so out.loss is plain LM cross-entropy.

Tasks (add more over time; select with --tasks):
    perplexity   Turkish held-out Wikipedia PPL -- token-weighted, bootstrap 95% CI.
                 Faithful to project/evaluation/eval_perplexity.py (decontaminated
                 wiki_clean_heldout, shuffle + min_tokens, per-article max_length cap).
    exams        EXAMS-TR (mhardalov/exams, crosslingual_tr) multiple-choice accuracy,
                 log-likelihood over choice labels, chat-template for instruct models.
                 Fix vs project/evaluation/exams.py: the instruction lists each item's
                 ACTUAL labels (so E is offered when the item has an E choice), not a
                 hardcoded "A, B, C veya D". Logs --n_show (default 3) worked examples.

Usage:
    python scripts/eval_generative.py --adapter_dir models/qwen25-1.5b-midalign-l21 \
        --tasks perplexity --data_dir ../project/data/datasets
    python scripts/eval_generative.py --base_model Qwen/Qwen2.5-1.5B-Instruct --tasks perplexity ...
"""
import argparse, json, math
from collections import Counter
from pathlib import Path
import numpy as np, torch
from datasets import load_from_disk, load_dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--adapter_dir", default=None, help="PEFT adapter dir; omit for base-only baseline")
ap.add_argument("--base_model", default=None, help="default: adapter_config base_model_name_or_path")
ap.add_argument("--tasks", nargs="+", default=["perplexity"], help="which generative tasks to run")
ap.add_argument("--data_dir", default=str(Path.home() / "project/data/datasets"))
ap.add_argument("--output_dir", default=str(Path.home() / "mid-align/results/generative"))
# perplexity opts (mirror project/evaluation/eval_perplexity.py)
ap.add_argument("--wiki_dataset", default="wiki_clean_heldout")
ap.add_argument("--wiki_n", type=int, default=1000)
ap.add_argument("--min_tokens", type=int, default=256)
ap.add_argument("--max_length", type=int, default=1024)
ap.add_argument("--char_limit_guard", type=int, default=8000)
ap.add_argument("--n_bootstrap", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
# exams opts (mirror project/evaluation/exams.py)
ap.add_argument("--exams_split", default="validation", choices=["validation", "train"])
ap.add_argument("--exams_length_cutoff", type=int, default=512)
ap.add_argument("--exams_max_length", type=int, default=512)
ap.add_argument("--xnli_n", type=int, default=5010, help="XNLI-tr test examples to score")
ap.add_argument("--n_show", type=int, default=3, help="how many worked examples to print per task")
ap.add_argument("--dump_predictions", action="store_true",
                help="also write per-example (true, pred, pred_calibrated) for XNLI, so a "
                     "confusion matrix can be built without re-scoring")
args = ap.parse_args()

OUT = Path(args.output_dir); OUT.mkdir(parents=True, exist_ok=True)
adapter_dir = Path(args.adapter_dir) if args.adapter_dir else None
device = "cuda" if torch.cuda.is_available() else "cpu"


def log(m): print(f"  {m}", flush=True)
def banner(t): print(f"\n{'-'*60}\n  {t}\n{'-'*60}", flush=True)


# ---- resolve base model + output name ----
if adapter_dir is not None:
    with open(adapter_dir / "adapter_config.json") as f:
        base_model = args.base_model or json.load(f)["base_model_name_or_path"]
    name = adapter_dir.name
else:
    if args.base_model is None:
        raise ValueError("base-only mode needs --base_model")
    base_model = args.base_model
    name = f"base_{base_model.split('/')[-1]}"


# ---- load model (PEFT-aware; contrastive branch off) ----
banner(f"Loading {name}  (base={base_model})")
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

IS_INSTRUCT = tokenizer.chat_template is not None
log(f"chat_template detected: {IS_INSTRUCT}  ({'instruct' if IS_INSTRUCT else 'base'} prompting)")


# ---- TASK: perplexity ----
def task_perplexity():
    banner("Task: Turkish perplexity (wiki held-out)")
    ds = load_from_disk(str(Path(args.data_dir) / args.wiki_dataset))
    if isinstance(ds, DatasetDict):
        ds = ds["train"]
    ds = ds.shuffle(seed=args.seed)

    total_loss, total_tokens, art = 0.0, 0, []
    kept_ppls, n_scanned, n_short = [], 0, 0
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
        art.append((loss, nt)); kept_ppls.append(math.exp(loss))
        if len(art) >= args.wiki_n:
            break

    ppl = math.exp(total_loss / total_tokens) if total_tokens else float("inf")
    rng = np.random.default_rng(args.seed)
    losses = np.array([l for l, _ in art]); ntoks = np.array([n for _, n in art])
    boot = np.empty(args.n_bootstrap)
    for i in range(args.n_bootstrap):
        idx = rng.integers(0, len(losses), size=len(losses))
        boot[i] = math.exp((losses[idx] * ntoks[idx]).sum() / ntoks[idx].sum())
    ci_lo, ci_hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    log(f"Turkish PPL = {ppl:.2f}  95% CI [{ci_lo:.2f}, {ci_hi:.2f}]  "
        f"(n={len(art)}, scanned={n_scanned}, skipped_short={n_short})")
    return {"dataset": args.wiki_dataset, "n_articles": len(art),
            "perplexity": round(ppl, 2), "ppl_ci_95": [round(ci_lo, 2), round(ci_hi, 2)],
            "ppl_median": round(float(np.median(kept_ppls)), 2)}


# ---- TASK: EXAMS Turkish multiple-choice (mhardalov/exams, crosslingual_tr) ----
def _exams_labels_phrase(labels):
    # dynamic instruction: list the example's ACTUAL choice labels, incl. E when present
    # (fixes exams.py bug where the instruction was hardcoded "A, B, C veya D")
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + " or " + labels[-1]


def _exams_build_prompt(stem, texts, labels):
    body = "\n".join([stem, ""] + [f"{lab}) {txt}" for lab, txt in zip(labels, texts)])
    if IS_INSTRUCT:
        instruction = body + f"\n\nAnswer with only a single letter: {_exams_labels_phrase(labels)}."
        msgs = [{"role": "user", "content": instruction}]
        try:
            return tokenizer.apply_chat_template(msgs, enable_thinking=False, tokenize=False, add_generation_prompt=True)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return body + "\n\nAnswer:"


# Content-free inputs for contextual calibration (Zhao et al. 2021). The letter log-probs
# a template induces when the question carries no information ARE the template's own prior;
# subtracting them leaves only question-dependent evidence. Needed because every model we
# compare -- the base model included -- answers with a strong single-letter prior, so raw
# accuracy conflates "knows the answer" with "prefers the letter the data happens to favour".
_CONTENT_FREE = ["N/A", "", "[MASK]"]


@torch.no_grad()
def _ll_score(prompt, completion):
    """Mean log-likelihood of `completion` tokens given `prompt` (shared by MC tasks)."""
    enc_p = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.exams_max_length)
    enc_f = tokenizer(prompt + completion, return_tensors="pt", truncation=True,
                      max_length=args.exams_max_length).to(device)
    plen = enc_p["input_ids"].shape[1]
    logits = model(**enc_f).logits[0]
    comp_logits = logits[plen - 1:-1]
    comp_ids = enc_f["input_ids"][0, plen:]
    if comp_ids.shape[0] == 0:
        return float("-inf")
    lp = torch.log_softmax(comp_logits, dim=-1)
    return lp[torch.arange(len(comp_ids)), comp_ids].mean().item()


def task_exams():
    banner("Task: EXAMS Turkish (crosslingual_tr)")
    # flat JSON (converted from mhardalov/exams) -- bypasses the datasets-version feature
    # schema incompatibility between the cache (datasets 4.x) and midalign env (datasets 2.20)
    with open(Path(args.data_dir) / "exams_tr_flat" / f"{args.exams_split}.json", encoding="utf-8") as f:
        rows = json.load(f)
    fmt = "{}" if IS_INSTRUCT else " {}"  # instruct chat prompt ends in whitespace already

    keep = []
    for ex in rows:
        p = _exams_build_prompt(ex["stem"], ex["texts"], ex["labels"])
        prefix = "" if IS_INSTRUCT else " "
        L = max(len(tokenizer(p + prefix + lab)["input_ids"]) for lab in ex["labels"])
        if L < args.exams_length_cutoff:
            keep.append(ex)
    log(f"kept {len(keep)}/{len(rows)} examples (< {args.exams_length_cutoff} tokens)")

    # Contextual calibration, same idea as XNLI but the prior has to be per label SET:
    # the instruction phrase names the example's actual choices, so an A-D question and an
    # A-E question induce different letter priors. A handful of forwards per distinct set.
    prior_cache = {}

    def exams_prior(labels):
        key = tuple(labels)
        if key not in prior_cache:
            sums = {lab: [] for lab in labels}
            for cf in _CONTENT_FREE:
                p = _exams_build_prompt(cf, [cf] * len(labels), labels)
                for lab in labels:
                    sums[lab].append(_ll_score(p, fmt.format(lab)))
            prior_cache[key] = {lab: sum(v) / len(v) for lab, v in sums.items()}
            log(f"letter prior for {''.join(labels)}: "
                f"{'  '.join(f'{k}={v:.3f}' for k, v in prior_cache[key].items())}")
        return prior_cache[key]

    correct, n, pred_counts, shown = 0, 0, Counter(), 0
    correct_cal, pred_counts_cal = 0, Counter()
    for ex in keep:
        texts, labels = ex["texts"], ex["labels"]
        prompt = _exams_build_prompt(ex["stem"], texts, labels)
        scores = {lab: _ll_score(prompt, fmt.format(lab)) for lab in labels}
        pred = max(scores, key=scores.get)
        prior = exams_prior(labels)
        cal = {lab: scores[lab] - prior[lab] for lab in labels}
        pred_cal = max(cal, key=cal.get)
        true = ex["answerKey"]
        n += 1; pred_counts[pred] += 1; pred_counts_cal[pred_cal] += 1
        if pred == true:
            correct += 1
        if pred_cal == true:
            correct_cal += 1
        if shown < args.n_show:
            shown += 1
            hit = "OK" if pred == true else "MISS"
            log(f"  [{hit}] {ex['stem'][:80]}")
            for lab, txt in zip(labels, texts):
                mark = " <-- TRUE" if lab == true else (" <-- PRED" if lab == pred else "")
                log(f"        {lab}) {txt[:70]}{mark}")
            log(f"        pred={pred} pred_cal={pred_cal}  scores: {'  '.join(f'{k}={v:.3f}' for k,v in sorted(scores.items()))}")
    acc = correct / n if n else 0.0
    acc_cal = correct_cal / n if n else 0.0
    log(f"EXAMS-TR accuracy = {acc:.4f}  ({correct}/{n})  pred_dist={dict(pred_counts)}")
    log(f"EXAMS-TR accuracy CALIBRATED = {acc_cal:.4f}  ({correct_cal}/{n})  pred_dist={dict(pred_counts_cal)}")
    return {"dataset": "mhardalov/exams crosslingual_tr (flat)", "split": args.exams_split,
            "n_examples": n, "accuracy": round(acc, 4), "pred_distribution": dict(pred_counts),
            "accuracy_calibrated": round(acc_cal, 4),
            "pred_distribution_calibrated": dict(pred_counts_cal),
            "letter_prior_content_free": {"".join(k): {kk: round(vv, 4) for kk, vv in v.items()}
                                          for k, v in prior_cache.items()}}


# ---- TASK: XNLI Turkish (zero-shot generative NLI) ----
# English task framing + Turkish premise/hypothesis = cross-lingual instruction following,
# same spirit as EXAMS. Report pred_distribution to expose letter-prior bias (the reason
# a linear probe -- project/evaluation/nli_probe.py -- is the bias-free complement).
_XNLI_L2LETTER = {0: "A", 1: "B", 2: "C"}  # 0=entailment 1=neutral 2=contradiction


def _xnli_prompt(premise, hypothesis):
    body = (f"Premise: {premise}\n"
            f"Hypothesis: {hypothesis}\n"
            f"A) Entailment: the hypothesis follows from the premise.\n"
            f"B) Neutral: the hypothesis neither clearly follows nor contradicts.\n"
            f"C) Contradiction: the hypothesis contradicts the premise.")
    if IS_INSTRUCT:
        instruction = body + "\n\nAnswer with only a single letter: A, B or C."
        msgs = [{"role": "user", "content": instruction}]
        try:
            return tokenizer.apply_chat_template(msgs, enable_thinking=False, tokenize=False, add_generation_prompt=True)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return body + "\n\nAnswer:"


def _xnli_letter_prior(fmt, letters):
    """Mean per-letter log-prob over content-free prompts. A handful of extra forwards."""
    sums = {lt: [] for lt in letters}
    for cf in _CONTENT_FREE:
        prompt = _xnli_prompt(cf, cf)
        for lt in letters:
            sums[lt].append(_ll_score(prompt, fmt.format(lt)))
    prior = {lt: sum(v) / len(v) for lt, v in sums.items()}
    log(f"letter prior (content-free): {'  '.join(f'{k}={v:.3f}' for k, v in prior.items())}")
    return prior


def task_xnli():
    banner("Task: XNLI Turkish (zero-shot, generative)")
    ds = load_from_disk(str(Path(args.data_dir) / "xnli_tr"))["test"]
    if args.xnli_n and args.xnli_n < len(ds):
        ds = ds.select(range(args.xnli_n))
    log(f"examples: {len(ds)}")
    fmt = "{}" if IS_INSTRUCT else " {}"
    letters = ["A", "B", "C"]
    prior = _xnli_letter_prior(fmt, letters)
    correct, n, pred_counts, shown = 0, 0, Counter(), 0
    correct_cal, pred_counts_cal = 0, Counter()
    records = [] if args.dump_predictions else None
    for ex in ds:
        prompt = _xnli_prompt(ex["premise"], ex["hypothesis"])
        scores = {lt: _ll_score(prompt, fmt.format(lt)) for lt in letters}
        pred = max(scores, key=scores.get)
        # Calibrated prediction reuses the SAME scores -- no second pass over the data.
        cal = {lt: scores[lt] - prior[lt] for lt in letters}
        pred_cal = max(cal, key=cal.get)
        true = _XNLI_L2LETTER[int(ex["label"])]
        n += 1; pred_counts[pred] += 1; pred_counts_cal[pred_cal] += 1
        if records is not None:
            records.append({"true": true, "pred": pred, "pred_cal": pred_cal,
                            "scores": {k: round(v, 5) for k, v in scores.items()}})
        if pred == true:
            correct += 1
        if pred_cal == true:
            correct_cal += 1
        if shown < args.n_show:
            shown += 1
            hit = "OK" if pred == true else "MISS"
            log(f"  [{hit}] P: {ex['premise'][:60]}  H: {ex['hypothesis'][:50]}")
            log(f"        true={true} pred={pred} pred_cal={pred_cal}  scores: {'  '.join(f'{k}={v:.3f}' for k,v in scores.items())}")
    acc = correct / n if n else 0.0
    acc_cal = correct_cal / n if n else 0.0
    log(f"XNLI-TR accuracy = {acc:.4f}  ({correct}/{n})  pred_dist={dict(pred_counts)}")
    log(f"XNLI-TR accuracy CALIBRATED = {acc_cal:.4f}  ({correct_cal}/{n})  pred_dist={dict(pred_counts_cal)}")
    if records is not None:
        dump = OUT / f"{name}_xnli_preds.json"
        with open(dump, "w") as fh:
            json.dump({"name": name, "letter_prior": {k: round(v, 5) for k, v in prior.items()},
                       "label_map": {"A": "entailment", "B": "neutral", "C": "contradiction"},
                       "records": records}, fh)
        log(f"  Saved per-example predictions -> {dump}")
    return {"dataset": "xnli_tr", "n_examples": n,
            "accuracy": round(acc, 4), "pred_distribution": dict(pred_counts),
            "accuracy_calibrated": round(acc_cal, 4),
            "pred_distribution_calibrated": dict(pred_counts_cal),
            "letter_prior_content_free": {k: round(v, 4) for k, v in prior.items()}}


TASKS = {"perplexity": task_perplexity, "exams": task_exams, "xnli": task_xnli}

results = {"name": name, "base_model": base_model, "adapter": str(adapter_dir) if adapter_dir else None, "tasks": {}}
for t in args.tasks:
    if t not in TASKS:
        raise ValueError(f"unknown task '{t}'; available: {list(TASKS)}")
    results["tasks"][t] = TASKS[t]()

out_path = OUT / f"{name}_generative.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
banner("SUMMARY")
print(json.dumps(results["tasks"], indent=2, ensure_ascii=False))
log(f"Saved -> {out_path}")
