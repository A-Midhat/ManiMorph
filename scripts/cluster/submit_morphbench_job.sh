#!/bin/bash
#SBATCH --account=def-gberseth
#SBATCH --job-name=manimorph-morphbench
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Train one method/seed on a MorphBench task, then evaluate the final checkpoint
# on every training and held-out morphology. Submit through
# scripts/cluster/launch_morphbench.sh, which sets the resources and exports.

set -eEuo pipefail
export PYTHONDONTWRITEBYTECODE=1

REPO_ROOT=${MANIMORPH_REPO_ROOT:?Submit through scripts/cluster/launch_morphbench.sh}
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

CONFIG_FILE=${1:?Usage: submit_morphbench_job.sh <config.yaml> <seed> <run-id>}
SEED=${2:?seed required}
RUN_ID=${3:?run id required}
METHOD=$(basename "$CONFIG_FILE" .yaml)
TASK=${MANIMORPH_TASK:?Submit through scripts/cluster/launch_morphbench.sh}
TASK_NAMES=${MANIMORPH_TASKS:?Submit through scripts/cluster/launch_morphbench.sh}
TASKS="['${TASK_NAMES//+/\',\'}']"

: "${SCRATCH:?SCRATCH must be set by the cluster environment}"
: "${MORPHBENCH_ROOT:?MORPHBENCH_ROOT must point at the pinned MorphBench checkout}"
VENV_DIR="${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-morphbench-py311}"
if [ ! -f "$VENV_DIR/.morphbench-ready" ]; then
    echo "Verified environment not found: $VENV_DIR (run scripts/cluster/setup_env_morphbench.sh)" >&2
    exit 1
fi

CURRENT_COMMIT=$(git rev-parse HEAD)
if [ -n "${EXPECTED_GIT_COMMIT:-}" ] && [ "$CURRENT_COMMIT" != "$EXPECTED_GIT_COMMIT" ]; then
    echo "Git commit changed after submission: expected $EXPECTED_GIT_COMMIT, found $CURRENT_COMMIT" >&2
    exit 1
fi
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "Refusing to train from a dirty tracked worktree" >&2
    exit 1
fi

OUT_DIR="${MANIMORPH_OUTPUT_ROOT:-$SCRATCH/manimorph-runs}/$RUN_ID/$TASK/$METHOD/seed_$SEED"
if [ -e "$OUT_DIR" ]; then
    echo "Refusing to overwrite existing output: $OUT_DIR" >&2
    exit 1
fi
mkdir -p "$OUT_DIR"

on_exit() {
    local rc=$?
    rm -f "$OUT_DIR/RUNNING"
    if [ "$rc" -eq 0 ]; then touch "$OUT_DIR/COMPLETED"; else touch "$OUT_DIR/FAILED"; fi
    printf 'exit_code=%s\nfinished_utc=%s\n' "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT_DIR/exit_status.txt"
}
trap on_exit EXIT
touch "$OUT_DIR/RUNNING"

{
    echo "run_id=$RUN_ID"
    echo "method=$METHOD"
    echo "task=$TASK"
    echo "control=${MANIMORPH_CONTROL:-joint}"
    echo "home_pose=${MANIMORPH_HOME_POSE:-zero}"
    echo "seed=$SEED"
    echo "config=$CONFIG_FILE"
    echo "branch=$(git branch --show-current)"
    echo "commit=$CURRENT_COMMIT"
    echo "morphbench_root=$MORPHBENCH_ROOT"
    echo "morphbench_commit=$(cat "$MORPHBENCH_ROOT/COMMIT" 2>/dev/null || echo unknown)"
    echo "hostname=$(hostname)"
    echo "slurm_job_id=${SLURM_JOB_ID:-unknown}"
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT_DIR/provenance.env"

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
source "$VENV_DIR/bin/activate"
cp "$VENV_DIR/requirements.freeze.txt" "$OUT_DIR/"

export MUJOCO_GL=osmesa
# One BLAS/OpenMP thread per env worker; 32 workers already fill the CPUs.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export WANDB_DIR="$OUT_DIR/wandb"
export WANDB_CONSOLE=off
export WANDB_DISABLE_CODE=true
export WANDB_DISABLE_GIT=true
export WANDB_NAME="${TASK}-${METHOD}-s${SEED}"
export WANDB_RUN_GROUP="${RUN_ID}-${METHOD}"
export WANDB_TAGS="morphbench,$TASK,$METHOD"

EXTRA_OPTS=(MORPHBENCH.HOME_POSE "${MANIMORPH_HOME_POSE:-zero}")
case "${MANIMORPH_CONTROL:-joint}" in
    joint) ;;
    cartesian) EXTRA_OPTS+=(ROBOSUITE.CONTROLLERS "['OSC_POSITION']" MODEL.TRANSFORMER.DECODER_OUT_DIM 3 MORPHBENCH.IK_MODE position) ;;
    mixed) EXTRA_OPTS+=(MORPHBENCH.CONTROLLERS "['JOINT_VELOCITY','OSC_POSITION']" MODEL.TRANSFORMER.DECODER_OUT_DIM 3 MORPHBENCH.IK_MODE position) ;;
    *) echo "Unknown control: $MANIMORPH_CONTROL" >&2; exit 1 ;;
esac
case "${WANDB_MODE_REQUEST:-offline}" in
    disabled) EXTRA_OPTS+=(LOGGING.USE_WANDB False) ;;
    offline) export WANDB_MODE=offline ;;
    *) echo "W&B mode must be offline or disabled on compute nodes" >&2; exit 1 ;;
esac
if [ "${MANIMORPH_SMOKE:-0}" = "1" ]; then
    EXTRA_OPTS+=(PPO.NUM_ENVS 4 PPO.TIMESTEPS 128 PPO.BATCH_SIZE 128
                 PPO.MAX_STATE_ACTION_PAIRS 1536.0 LOG_PERIOD 1 CHECKPOINT_PERIOD 1)
    EVAL_EPISODES=4
else
    EVAL_EPISODES=${MANIMORPH_EVAL_EPISODES:-50}
fi
# Optional extra "KEY VALUE" config overrides, e.g. for a timing run.
read -r -a TRAIN_OPTS <<< "${MANIMORPH_TRAIN_OPTS:-}"
EXTRA_OPTS+=("${TRAIN_OPTS[@]}")
echo "train_opts=${MANIMORPH_TRAIN_OPTS:-}" >> "$OUT_DIR/provenance.env"
DEVICE=cpu
if nvidia-smi -L > "$OUT_DIR/gpu.txt" 2>&1; then DEVICE=cuda:0; fi

python -u tools/train_ppo.py \
    --cfg "$CONFIG_FILE" \
    RNG_SEED "$SEED" \
    OUT_DIR "$OUT_DIR" \
    DEVICE "$DEVICE" \
    MORPHBENCH.ROOT "$MORPHBENCH_ROOT" \
    MORPHBENCH.TASKS "$TASKS" \
    "${EXTRA_OPTS[@]}"

python -u tools/morphbench_eval.py \
    --run_dir "$OUT_DIR" \
    --episodes "$EVAL_EPISODES" \
    --num_envs "${MANIMORPH_EVAL_ENVS:-8}" \
    --out "$OUT_DIR/eval.csv"
