#!/bin/bash
#SBATCH --account=def-gberseth
#SBATCH --time=4-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --job-name=manimorph-representation
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Object-as-node vs late-fusion ablation, multi-robot multi-task (the
# unrestricted ROBOSUITE block in configs/cluster/modumorph.yaml: 5 robots x
# Door/Wipe/Lift). See docs/experiments/2026-10-05-node-vs-late-fusion.md.

set -eEuo pipefail
export PYTHONDONTWRITEBYTECODE=1

REPO_ROOT=${MANIMORPH_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
if [ ! -d "$REPO_ROOT/.git" ]; then
    echo "ManiMorph repository not found: $REPO_ROOT" >&2
    exit 1
fi
cd "$REPO_ROOT"

CONFIG_FILE=${1:-}
SEED=${2:-}
REPRESENTATION=${3:-}
RUN_ID=${4:-${MANIMORPH_CAMPAIGN:-}}

if [ -z "$CONFIG_FILE" ] || [ -z "$SEED" ] || [ -z "$REPRESENTATION" ] || [ -z "$RUN_ID" ]; then
    echo "Usage: sbatch submit_representation_job.sh <config.yaml> <seed> <node|late_fusion> <run-id>" >&2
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
case "$REPRESENTATION" in
    node|late_fusion) ;;
    *)
        echo "Representation must be node or late_fusion: $REPRESENTATION" >&2
        exit 1
        ;;
esac
if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Unsafe run ID: $RUN_ID" >&2
    exit 1
fi

METHOD=${MANIMORPH_METHOD:-$(basename "$CONFIG_FILE" .yaml)}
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
    exit 1
fi

OUTPUT_ROOT=${MANIMORPH_OUTPUT_ROOT:-$SCRATCH/manimorph-runs}
OUT_DIR="$OUTPUT_ROOT/$RUN_ID/$REPRESENTATION/$METHOD/seed_$SEED"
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
    echo "representation=$REPRESENTATION"
    echo "seed=$SEED"
    echo "config=$CONFIG_FILE"
    echo "repo=$REPO_ROOT"
    echo "branch=$CURRENT_BRANCH"
    echo "commit=$CURRENT_COMMIT"
    echo "hostname=$(hostname)"
    echo "slurm_job_id=${SLURM_JOB_ID:-unknown}"
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "command=$0 $*"
} > "$OUT_DIR/provenance.env"
git status --short --branch > "$OUT_DIR/git_status.txt"

WANDB_MODE_REQUEST=${WANDB_MODE_OVERRIDE:-offline}

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
if [ "$WANDB_MODE_REQUEST" = "online" ]; then
    module load httpproxy/1.0
fi
source "$VENV_DIR/bin/activate"

export MUJOCO_GL=osmesa
export PYTHONUNBUFFERED=1
export WANDB_DIR="$OUT_DIR/wandb"
export WANDB_CONSOLE=off
export WANDB_DISABLE_CODE=true
export WANDB_DISABLE_GIT=true
export WANDB_IGNORE_GLOBS="*"
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-300}"
export WANDB_NAME="${METHOD}-${REPRESENTATION}-s${SEED}"
export WANDB_RUN_GROUP="${RUN_ID}-${METHOD}-${REPRESENTATION}"

WANDB_PROJECT_REQUEST=${WANDB_PROJECT_OVERRIDE:-ManiMorph-NodeVsLateFusion}
export WANDB_PROJECT="$WANDB_PROJECT_REQUEST"

EXTRA_OPTS=(LOGGING.PROJECT "$WANDB_PROJECT_REQUEST")
case "$WANDB_MODE_REQUEST" in
    disabled)
        EXTRA_OPTS+=(LOGGING.USE_WANDB False)
        ;;
    offline)
        export WANDB_MODE=offline
        ;;
    online)
        unset WANDB_MODE
        ;;
    *)
        echo "Invalid W&B mode: $WANDB_MODE_REQUEST" >&2
        exit 1
        ;;
esac

if [ "$REPRESENTATION" = "late_fusion" ]; then
    EXTRA_OPTS+=(MODEL.ADD_OBJECT_NODE False MODEL.OBJECT_POSE_IN_CONTEXT False)
fi

echo "Run: $RUN_ID | method=$METHOD representation=$REPRESENTATION seed=$SEED"
echo "Output: $OUT_DIR"

python -u tools/train_ppo.py \
    --cfg "$CONFIG_FILE" \
    RNG_SEED "$SEED" \
    OUT_DIR "$OUT_DIR" \
    DEVICE cuda:0 \
    "${EXTRA_OPTS[@]}"

RUN_COMPLETED=1
