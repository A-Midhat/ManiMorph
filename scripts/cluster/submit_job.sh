#!/bin/bash
#SBATCH --account=def-gberseth
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --job-name=manimorph
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=alimidhat61@gmail.com
#SBATCH --mail-type=END,FAIL

set -eEuo pipefail
export PYTHONDONTWRITEBYTECODE=1

REPO_ROOT=${MANIMORPH_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
if [ ! -d "$REPO_ROOT/.git" ]; then
    echo "ManiMorph repository not found: $REPO_ROOT" >&2
    echo "Submit through scripts/cluster/launch_all.sh so MANIMORPH_REPO_ROOT is exported." >&2
    exit 1
fi
cd "$REPO_ROOT"

# Never silently import an editable install from another checkout.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

CONFIG_FILE=${1:-}
SEED=${2:-}
CONTROLLER=${3:-}
RUN_ID=${4:-${MANIMORPH_CAMPAIGN:-}}
CONFIG_OVERRIDES=("${@:5}")

if [ -z "$CONFIG_FILE" ] || [ -z "$SEED" ] || [ -z "$CONTROLLER" ] || [ -z "$RUN_ID" ]; then
    echo "Usage: sbatch submit_job.sh <config.yaml> <seed> <osc|jnt> <run-id> [KEY VALUE ...]" >&2
    exit 1
fi
if [ $(( ${#CONFIG_OVERRIDES[@]} % 2 )) -ne 0 ]; then
    echo "Config overrides must be KEY VALUE pairs" >&2
    exit 1
fi
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Config not found: $CONFIG_FILE" >&2
    exit 1
fi
if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
    echo "Seed must be an integer: $SEED" >&2
    exit 1
fi
case "$CONTROLLER" in
    osc|jnt) ;;
    *)
        echo "Controller must be osc or jnt: $CONTROLLER" >&2
        exit 1
        ;;
esac
if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Unsafe run ID: $RUN_ID" >&2
    exit 1
fi

METHOD=${MANIMORPH_METHOD:-$(basename "$CONFIG_FILE" .yaml)}
METHOD=${METHOD%_jnt}
EXPECTED_COMMIT=${EXPECTED_GIT_COMMIT:-}
EXPECTED_BRANCH=${EXPECTED_GIT_BRANCH:-}
CURRENT_COMMIT=$(git rev-parse HEAD)
CURRENT_BRANCH=$(git branch --show-current)
if [ -n "$EXPECTED_COMMIT" ] && [ "$CURRENT_COMMIT" != "$EXPECTED_COMMIT" ]; then
    echo "Git commit changed after submission: expected $EXPECTED_COMMIT, found $CURRENT_COMMIT" >&2
    exit 1
fi
if [ -n "$EXPECTED_BRANCH" ] && [ "$CURRENT_BRANCH" != "$EXPECTED_BRANCH" ]; then
    echo "Git branch changed after submission: expected $EXPECTED_BRANCH, found $CURRENT_BRANCH" >&2
    exit 1
fi
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "Refusing to train from a dirty tracked worktree" >&2
    exit 1
fi

: "${SCRATCH:?SCRATCH must be set by the cluster environment}"
VENV_DIR="${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-icra27-py311}"
if [ ! -f "$VENV_DIR/.manimorph-ready" ] || [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "Verified environment not found: $VENV_DIR" >&2
    echo "Run scripts/cluster/setup_env.sh before submitting jobs." >&2
    exit 1
fi

OUTPUT_ROOT=${MANIMORPH_OUTPUT_ROOT:-$SCRATCH/manimorph-runs}
OUT_DIR="$OUTPUT_ROOT/$RUN_ID/$CONTROLLER/$METHOD/seed_$SEED"
if [ -e "$OUT_DIR" ]; then
    echo "Refusing to overwrite existing output: $OUT_DIR" >&2
    exit 1
fi
mkdir -p "$(dirname "$OUT_DIR")" logs
mkdir "$OUT_DIR"

RUN_COMPLETED=0
TERMINATION_SIGNAL=""

on_signal() {
    TERMINATION_SIGNAL=$1
    exit "$2"
}

on_exit() {
    local shell_rc=$?
    local effective_rc=$shell_rc
    local completed=false
    trap - EXIT

    if [ "$shell_rc" -eq 0 ] && [ "$RUN_COMPLETED" -eq 1 ]; then
        completed=true
    elif [ "$effective_rc" -eq 0 ]; then
        effective_rc=1
    fi

    rm -f "$OUT_DIR/RUNNING" "$OUT_DIR/COMPLETED" "$OUT_DIR/FAILED"
    printf \
        'exit_code=%s\nshell_exit_code=%s\ntraining_completed=%s\ntermination_signal=%s\nfinished_utc=%s\n' \
        "$effective_rc" \
        "$shell_rc" \
        "$RUN_COMPLETED" \
        "${TERMINATION_SIGNAL:-none}" \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        > "$OUT_DIR/exit_status.txt"
    if [ "$completed" = true ]; then
        touch "$OUT_DIR/COMPLETED"
    else
        touch "$OUT_DIR/FAILED"
    fi
    exit "$effective_rc"
}
trap on_exit EXIT
trap 'on_signal HUP 129' HUP
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
touch "$OUT_DIR/RUNNING"

cp "$CONFIG_FILE" "$OUT_DIR/source_config.yaml"
{
    echo "run_id=$RUN_ID"
    echo "method=$METHOD"
    echo "controller=$CONTROLLER"
    echo "seed=$SEED"
    echo "config=$CONFIG_FILE"
    echo "repo=$REPO_ROOT"
    echo "branch=$CURRENT_BRANCH"
    echo "commit=$CURRENT_COMMIT"
    echo "hostname=$(hostname)"
    echo "slurm_job_id=${SLURM_JOB_ID:-unknown}"
    echo "start_dependency=${MANIMORPH_START_DEPENDENCY:-none}"
    echo "gpu_request=${MANIMORPH_GRES:-unknown}"
    echo "cpu_request=${MANIMORPH_CPUS_PER_TASK:-unknown}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-unknown}"
    echo "slurm_job_gpus=${SLURM_JOB_GPUS:-unknown}"
    echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unknown}"
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "command=$0 $*"
    printf 'config_overrides='
    printf '%q ' "${CONFIG_OVERRIDES[@]}"
    printf '\n'
} > "$OUT_DIR/provenance.env"
git status --short --branch > "$OUT_DIR/git_status.txt"

WANDB_MODE_REQUEST=${WANDB_MODE_OVERRIDE:-disabled}

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
if [ "$WANDB_MODE_REQUEST" = "online" ]; then
    module load httpproxy/1.0
    if ! curl --silent --show-error --max-time 15 --output /dev/null https://api.wandb.ai; then
        echo "W&B endpoint is unreachable from the compute node through httpproxy/1.0" >&2
        exit 1
    fi
    echo "W&B compute-node network path verified"
fi
# The verified environment path is runtime-configured.
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

export MUJOCO_GL=osmesa
export PYTHONUNBUFFERED=1
export PROJECT=/project/def-gberseth/ali62
export WANDB_DIR="$OUT_DIR/wandb"
export WANDB_CONSOLE=off
export WANDB_DISABLE_CODE=true
export WANDB_DISABLE_GIT=true
export WANDB_IGNORE_GLOBS="*"
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-300}"
export MANIMORPH_METHOD="$METHOD"
export MANIMORPH_CONTROLLER="$CONTROLLER"
export MANIMORPH_CAMPAIGN="$RUN_ID"
export MANIMORPH_GIT_COMMIT="$CURRENT_COMMIT"
export MANIMORPH_GIT_BRANCH="$CURRENT_BRANCH"
export WANDB_NAME="${METHOD}-${CONTROLLER}-s${SEED}"
export WANDB_RUN_GROUP="${RUN_ID}-${METHOD}-${CONTROLLER}"

WANDB_PROJECT_REQUEST=${WANDB_PROJECT_OVERRIDE:-ICRA27-ManiMorph-5R3T}
WANDB_ENTITY_REQUEST=${WANDB_ENTITY_OVERRIDE:-alimidhat62-org}
SMOKE_MODE=${MANIMORPH_SMOKE:-0}
export WANDB_PROJECT="$WANDB_PROJECT_REQUEST"
export WANDB_ENTITY="$WANDB_ENTITY_REQUEST"

EXTRA_OPTS=(
    LOGGING.PROJECT "$WANDB_PROJECT_REQUEST"
    LOGGING.ENTITY "$WANDB_ENTITY_REQUEST"
    "${CONFIG_OVERRIDES[@]}"
)
if [ -n "${MANIMORPH_IN_SERIES:-}" ]; then
    EXTRA_OPTS+=(VECENV.IN_SERIES "$MANIMORPH_IN_SERIES")
fi
case "$WANDB_MODE_REQUEST" in
    disabled)
        EXTRA_OPTS+=(LOGGING.USE_WANDB False)
        export WANDB_MODE=disabled
        export WANDB_JOB_TYPE="disabled"
        ;;
    offline)
        EXTRA_OPTS+=(LOGGING.USE_WANDB True)
        export WANDB_MODE=offline
        export WANDB_JOB_TYPE="train"
        ;;
    online)
        EXTRA_OPTS+=(LOGGING.USE_WANDB True)
        unset WANDB_MODE
        export WANDB_JOB_TYPE="train"
        ;;
    *)
        echo "Invalid W&B mode: $WANDB_MODE_REQUEST" >&2
        exit 1
        ;;
esac

if [ "$SMOKE_MODE" = "1" ]; then
    EXTRA_OPTS+=(
        PPO.NUM_ENVS 2
        PPO.TIMESTEPS 32
        PPO.BATCH_SIZE 64
        PPO.MAX_STATE_ACTION_PAIRS 64.0
        LOG_PERIOD 1
        CHECKPOINT_PERIOD 1
    )
    export WANDB_JOB_TYPE="smoke"
    export WANDB_TAGS="smoke,$METHOD,$CONTROLLER"
else
    export WANDB_TAGS="full,$METHOD,$CONTROLLER"
fi

cp "$VENV_DIR/requirements.freeze.txt" "$OUT_DIR/requirements.freeze.txt"
{
    echo "requested_gres=${MANIMORPH_GRES:-unknown}"
    echo "requested_cpus_per_task=${MANIMORPH_CPUS_PER_TASK:-unknown}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-unknown}"
    echo "slurm_job_gpus=${SLURM_JOB_GPUS:-unknown}"
    echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unknown}"
    echo "slurm_mem_per_node=${SLURM_MEM_PER_NODE:-unknown}"
    echo "in_series_override=${MANIMORPH_IN_SERIES:-config}"
    nvidia-smi -L
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} | tee "$OUT_DIR/gpu.txt"

python -c 'import metamorph; from pathlib import Path; print("Imported source:", Path(metamorph.__file__).resolve())'

echo "Run: $RUN_ID | method=$METHOD controller=$CONTROLLER seed=$SEED"
echo "Git: $CURRENT_BRANCH @ $CURRENT_COMMIT"
echo "Output: $OUT_DIR"
echo "W&B: $WANDB_ENTITY_REQUEST/$WANDB_PROJECT_REQUEST ($WANDB_MODE_REQUEST)"

GATE_ARGS=()
if [ -n "${MANIMORPH_RESOURCE_GATE_ITERS:-}" ]; then
    GATE_ARGS=(--resource-gate-iters "$MANIMORPH_RESOURCE_GATE_ITERS")
fi
/usr/bin/time -v -o "$OUT_DIR/process_resources.txt" python -u tools/train_ppo.py \
    --cfg "$CONFIG_FILE" \
    "${GATE_ARGS[@]}" \
    RNG_SEED "$SEED" \
    OUT_DIR "$OUT_DIR" \
    DEVICE cuda:0 \
    "${EXTRA_OPTS[@]}"

RUN_COMPLETED=1
