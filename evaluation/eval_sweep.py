"""
eval_sweep.py
=============
Submits the Qwen3-1.7B training-stage roster to eval_ppl.sh as separate SLURM
jobs (same eval_perplexity.py code, unchanged -- this is an orchestrator, not
a reimplementation). One sbatch call per model so they run in parallel across
the GPU queue instead of serialized.

Wiki perplexity ONLY (not the full 5-task suite -- no retrieval/XNLI/FLORES/
NLI-probe) -- --layer doesn't apply here at all: perplexity comes from the LM
head, independent of representation layer, so there's nothing to vary between
the alternating checkpoints beyond which checkpoint it is.

Scored against the decontaminated held-out set (wiki_clean_heldout) with
wiki_n=1000 / max_length=1024, baked into eval_ppl.sh.

Usage (run from anywhere -- paths are resolved relative to this file):
    python eval_sweep.py             # submit everything
    python eval_sweep.py --dry_run   # print the sbatch commands without submitting
"""
import argparse
import subprocess
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_DIR / "scripts"

BASE_MODELS = [
    "Qwen/Qwen3-1.7B-Base",
    "/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-tr-cpt",
    "/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-alternating-middle",
    "/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-alternating-final",
    "/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-alternating-18",
]

ap = argparse.ArgumentParser()
ap.add_argument("--dry_run", action="store_true", help="print sbatch commands, don't submit")
args = ap.parse_args()

submitted = []

for model in BASE_MODELS:
    cmd = ["sbatch", "--parsable", str(SCRIPTS_DIR / "eval_ppl.sh"), model]
    print(" ".join(cmd))
    if not args.dry_run:
        out = subprocess.run(cmd, cwd=SCRIPTS_DIR, capture_output=True, text=True)
        job_id = out.stdout.strip()
        print(f"  -> job {job_id}" if out.returncode == 0 else f"  -> FAILED: {out.stderr.strip()}")
        submitted.append((model, job_id))

if not args.dry_run and submitted:
    summary_path = PROJECT_DIR / "results" / "eval_sweep_jobs.txt"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        for model, job_id in submitted:
            f.write(f"{job_id}\t{model}\n")
    print(f"\nSubmitted {len(submitted)} jobs. Summary: {summary_path}")
    print("Track with: squeue -u $USER")
