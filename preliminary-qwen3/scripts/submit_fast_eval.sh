#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
JOB_SCRIPT="${1:-exams_qwen17b.sh}"
JOBS=()

submit_job () {
    PARTITION=$1
    JOBID=$(sbatch --parsable --partition="$PARTITION" "$SCRIPT_DIR/$JOB_SCRIPT" 2>&1)

    if ! [[ "$JOBID" =~ ^[0-9]+$ ]]; then
        echo "❌ Failed on $PARTITION  →  $JOBID"
    else
        echo "✅ Submitted $JOBID to $PARTITION"
        JOBS+=("$JOBID")
    fi
}
submit_job lrz-hgx-h100-94x4
submit_job lrz-dgx-a100-80x8
submit_job lrz-hgx-a100-80x4
submit_job lrz-v100x2
submit_job lrz-dgx-1-v100x8
submit_job lrz-hpe-p100x4
submit_job lrz-dgx-1-p100x8
submit_job lrz-dgx-a100-40x8-mig


echo ""
echo "Submitted jobs: ${JOBS[@]}"
