#!/bin/bash
#SBATCH --account=def-gberseth
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=mm-eval
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -eEuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

REPO_ROOT=${MANIMORPH_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
SOURCE_CAMPAIGN=${MANIMORPH_SOURCE_CAMPAIGN:?MANIMORPH_SOURCE_CAMPAIGN is required}
EVAL_CAMPAIGN=${MANIMORPH_EVAL_CAMPAIGN:?MANIMORPH_EVAL_CAMPAIGN is required}
PROFILE=${MANIMORPH_EVAL_PROFILE:?MANIMORPH_EVAL_PROFILE is required}
METHOD=${MANIMORPH_METHOD:?MANIMORPH_METHOD is required}
CONTROLLER=${MANIMORPH_CONTROLLER:?MANIMORPH_CONTROLLER is required}
SEED=${MANIMORPH_SEED:?MANIMORPH_SEED is required}
EXPECTED_COMMIT=${EXPECTED_GIT_COMMIT:-}

cd "$REPO_ROOT"
CURRENT_COMMIT=$(git rev-parse HEAD)
CURRENT_BRANCH=$(git branch --show-current)
if [ -n "$EXPECTED_COMMIT" ] && [ "$CURRENT_COMMIT" != "$EXPECTED_COMMIT" ]; then
    echo "Evaluation commit changed after submission: expected $EXPECTED_COMMIT, found $CURRENT_COMMIT" >&2
    exit 1
fi
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "Refusing to evaluate from a dirty tracked worktree" >&2
    exit 1
fi

case "$CONTROLLER" in
    osc|jnt) ;;
    *) echo "Invalid controller: $CONTROLLER" >&2; exit 1 ;;
esac
if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
    echo "Invalid seed: $SEED" >&2
    exit 1
fi

: "${SCRATCH:?SCRATCH must be set}"
TRAIN_ROOT=${MANIMORPH_OUTPUT_ROOT:-$SCRATCH/manimorph-runs}
EVAL_ROOT=${MANIMORPH_EVAL_ROOT:-$SCRATCH/manimorph-evaluations}
RUN_DIR="$TRAIN_ROOT/$SOURCE_CAMPAIGN/$CONTROLLER/$METHOD/seed_$SEED"
OUT_DIR="$EVAL_ROOT/$EVAL_CAMPAIGN/$PROFILE/$CONTROLLER/$METHOD/seed_$SEED"
if [ ! -f "$RUN_DIR/COMPLETED" ] || [ ! -f "$RUN_DIR/Robosuite-v0.pt" ]; then
    echo "Completed source policy not found: $RUN_DIR" >&2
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
if [ -f "$OUT_DIR/results.jsonl" ] || [ -f "$OUT_DIR/provenance.json" ] || [ -f "$OUT_DIR/conditions.json" ]; then
    EXTRA_ARGS+=(--resume)
fi
if [ -n "${MANIMORPH_EVAL_EPISODES:-}" ]; then
    EXTRA_ARGS+=(--episodes "$MANIMORPH_EVAL_EPISODES")
fi
if [ -n "${MANIMORPH_EVAL_NUM_ENVS:-}" ]; then
    EXTRA_ARGS+=(--num-envs "$MANIMORPH_EVAL_NUM_ENVS")
fi
if [ -n "${MANIMORPH_EVAL_MAX_CONDITIONS:-}" ]; then
    EXTRA_ARGS+=(--max-conditions "$MANIMORPH_EVAL_MAX_CONDITIONS")
fi
if [ -n "${MANIMORPH_EVAL_CONDITION_REGEX:-}" ]; then
    EXTRA_ARGS+=(--condition-regex "$MANIMORPH_EVAL_CONDITION_REGEX")
fi

{
    echo "eval_campaign=$EVAL_CAMPAIGN"
    echo "source_campaign=$SOURCE_CAMPAIGN"
    echo "profile=$PROFILE"
    echo "method=$METHOD"
    echo "controller=$CONTROLLER"
    echo "seed=$SEED"
    echo "repo=$REPO_ROOT"
    echo "eval_branch=$CURRENT_BRANCH"
    echo "eval_commit=$CURRENT_COMMIT"
    echo "hostname=$(hostname)"
    echo "slurm_job_id=${SLURM_JOB_ID:-unknown}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-unknown}"
    echo "source_run=$RUN_DIR"
    echo "output=$OUT_DIR"
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT_DIR/job_provenance.env"

python -u tools/eval_generalization.py \
    --run-dir "$RUN_DIR" \
    --protocol configs/eval/generalization_v1.yaml \
    --profile "$PROFILE" \
    --output-dir "$OUT_DIR" \
    --method "$METHOD" \
    --controller "$CONTROLLER" \
    --training-seed "$SEED" \
    --device cpu \
    "${EXTRA_ARGS[@]}"

rm -f "$OUT_DIR/JOB_FAILED"
