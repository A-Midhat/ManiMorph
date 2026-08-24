#!/bin/bash
#SBATCH --account=def-gberseth
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --job-name=mm-video
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -eEuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

REPO_ROOT=${MANIMORPH_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
SOURCE_CAMPAIGN=${MANIMORPH_SOURCE_CAMPAIGN:?MANIMORPH_SOURCE_CAMPAIGN is required}
EVAL_CAMPAIGN=${MANIMORPH_EVAL_CAMPAIGN:?MANIMORPH_EVAL_CAMPAIGN is required}
VIDEO_CAMPAIGN=${MANIMORPH_VIDEO_CAMPAIGN:?MANIMORPH_VIDEO_CAMPAIGN is required}
PROFILE=${MANIMORPH_EVAL_PROFILE:?MANIMORPH_EVAL_PROFILE is required}
METHOD=${MANIMORPH_METHOD:?MANIMORPH_METHOD is required}
CONTROLLER=${MANIMORPH_CONTROLLER:?MANIMORPH_CONTROLLER is required}
SEED=${MANIMORPH_SEED:?MANIMORPH_SEED is required}
EXPECTED_COMMIT=${EXPECTED_GIT_COMMIT:-}

cd "$REPO_ROOT"
CURRENT_COMMIT=$(git rev-parse HEAD)
if [ -n "$EXPECTED_COMMIT" ] && [ "$CURRENT_COMMIT" != "$EXPECTED_COMMIT" ]; then
    echo "Video code commit changed after submission" >&2
    exit 1
fi
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "Refusing to render from a dirty tracked worktree" >&2
    exit 1
fi

: "${SCRATCH:?SCRATCH must be set}"
TRAIN_ROOT=${MANIMORPH_OUTPUT_ROOT:-$SCRATCH/manimorph-runs}
EVAL_ROOT=${MANIMORPH_EVAL_ROOT:-$SCRATCH/manimorph-evaluations}
VIDEO_ROOT=${MANIMORPH_VIDEO_ROOT:-$SCRATCH/manimorph-videos}
RUN_DIR="$TRAIN_ROOT/$SOURCE_CAMPAIGN/$CONTROLLER/$METHOD/seed_$SEED"
METRICS_DIR="$EVAL_ROOT/$EVAL_CAMPAIGN/$PROFILE/$CONTROLLER/$METHOD/seed_$SEED"
OUT_DIR="$VIDEO_ROOT/$VIDEO_CAMPAIGN/$PROFILE/$CONTROLLER/$METHOD/seed_$SEED"
if [ ! -f "$METRICS_DIR/COMPLETED" ]; then
    echo "Completed metrics not found: $METRICS_DIR" >&2
    exit 1
fi
mkdir -p "$OUT_DIR" logs

rm -f "$OUT_DIR/JOB_RUNNING" "$OUT_DIR/JOB_FAILED"
touch "$OUT_DIR/JOB_RUNNING"
on_exit() {
    local status=$?
    rm -f "$OUT_DIR/JOB_RUNNING"
    if [ "$status" -ne 0 ]; then
        printf 'exit_code=%s\nfinished_utc=%s\n' \
            "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT_DIR/JOB_FAILED"
    fi
    exit "$status"
}
trap on_exit EXIT

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
VENV_DIR=${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-icra27-py311}
if [ ! -f "$VENV_DIR/.manimorph-ready" ] || [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "Verified environment not found: $VENV_DIR" >&2
    exit 1
fi
source "$VENV_DIR/bin/activate"
export MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -u tools/patch_sawyer_asset.py \
    --provenance "$OUT_DIR/sawyer_asset_patch.json"

EXTRA_ARGS=()
if [ -f "$OUT_DIR/videos.jsonl" ] || [ -f "$OUT_DIR/provenance.json" ]; then
    EXTRA_ARGS+=(--resume)
fi
if [ -n "${MANIMORPH_VIDEO_CONDITION_REGEX:-}" ]; then
    EXTRA_ARGS+=(--condition-regex "$MANIMORPH_VIDEO_CONDITION_REGEX")
fi

{
    echo "video_campaign=$VIDEO_CAMPAIGN"
    echo "eval_campaign=$EVAL_CAMPAIGN"
    echo "source_campaign=$SOURCE_CAMPAIGN"
    echo "profile=$PROFILE"
    echo "method=$METHOD"
    echo "controller=$CONTROLLER"
    echo "seed=$SEED"
    echo "repo=$REPO_ROOT"
    echo "video_commit=$CURRENT_COMMIT"
    echo "hostname=$(hostname)"
    echo "slurm_job_id=${SLURM_JOB_ID:-unknown}"
    echo "source_run=$RUN_DIR"
    echo "metrics=$METRICS_DIR"
    echo "output=$OUT_DIR"
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT_DIR/job_provenance.env"

python -u tools/render_generalization_videos.py \
    --metrics-dir "$METRICS_DIR" \
    --run-dir "$RUN_DIR" \
    --output-dir "$OUT_DIR" \
    --controller "$CONTROLLER" \
    --attempts "${MANIMORPH_VIDEO_ATTEMPTS:-10}" \
    --device cpu \
    "${EXTRA_ARGS[@]}"

rm -f "$OUT_DIR/JOB_FAILED"
