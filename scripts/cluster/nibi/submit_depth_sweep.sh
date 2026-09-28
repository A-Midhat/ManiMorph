#!/bin/bash

# Array-job body for the Rodrigues depth sweep on Nibi.
#
# One array task = one (task, encoder, depth, seed) cell of
#   {door,lift} x {modumorph, modumorph_rodri} x {1,2,4,8,12} x 3 seeds = 60.
#
# Nibi differs from the Narval path in scripts/cluster/submit_job.sh in four
# ways, all of them load-bearing:
#   * the account is split by resource type -- def-gberseth_gpu, not def-gberseth
#   * GPUs are MIG slices named by their full device string. 1g.10gb is both
#     the right size (single robot, d_model 64 -- a whole 80GB H100 would idle)
#     and by far the least contended: the 2g/3g slices on the live MIG nodes
#     are almost always fully allocated, while dozens of 1g slices sit free.
#     The bottleneck here is CPU env stepping, not the GPU.
#   * there is NO httpproxy module and none is needed; compute nodes have
#     direct outbound network, so W&B works online without a proxy preflight
#   * $PROJECT and --mail-user belonged to another user's campaign; both dropped
#
# Submit through launch_depth_sweep.sh so the campaign metadata is exported.

#SBATCH --account=def-gberseth_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=16G
#SBATCH --time=2:59:00
#SBATCH --job-name=rodri-depth
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -eEuo pipefail
export PYTHONDONTWRITEBYTECODE=1

REPO_ROOT=${MANIMORPH_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)}
if [ ! -d "$REPO_ROOT/.git" ]; then
    echo "ManiMorph repository not found: $REPO_ROOT" >&2
    echo "Submit through scripts/cluster/nibi/launch_depth_sweep.sh." >&2
    exit 1
fi
cd "$REPO_ROOT"

RUN_ID=${MANIMORPH_CAMPAIGN:-}
if [ -z "$RUN_ID" ]; then
    echo "MANIMORPH_CAMPAIGN is unset; submit through launch_depth_sweep.sh" >&2
    exit 1
fi
if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Unsafe run ID: $RUN_ID" >&2
    exit 1
fi

# --------------------------------------------------------------------------- #
# Decode the array index into one matrix cell.
#
# Pure index arithmetic against the same ladders the launcher printed, so a
# requeued task always lands on the cell it started with. The ladder strings are
# exported by the launcher; the defaults here are the full sweep.
# --------------------------------------------------------------------------- #
# Colon separated, NOT comma: see the --export note in launch_depth_sweep.sh.
IFS=':' read -r -a TASKS    <<< "${MANIMORPH_TASKS:-door:lift}"
IFS=':' read -r -a ENCODERS <<< "${MANIMORPH_ENCODERS:-modumorph:modumorph_rodri}"
IFS=':' read -r -a DEPTHS   <<< "${MANIMORPH_DEPTHS:-1:2:4:8:12}"
IFS=':' read -r -a SEEDS    <<< "${MANIMORPH_SEEDS:-1409:2008:3296}"

INDEX=${SLURM_ARRAY_TASK_ID:-${MANIMORPH_CELL_INDEX:-}}
if [ -z "$INDEX" ]; then
    echo "No SLURM_ARRAY_TASK_ID and no MANIMORPH_CELL_INDEX to decode" >&2
    exit 1
fi

N_SEEDS=${#SEEDS[@]}
N_DEPTHS=${#DEPTHS[@]}
N_ENCODERS=${#ENCODERS[@]}
N_TASKS=${#TASKS[@]}
TOTAL=$((N_TASKS * N_ENCODERS * N_DEPTHS * N_SEEDS))
if [ "$INDEX" -ge "$TOTAL" ]; then
    echo "Array index $INDEX is outside the $TOTAL-cell matrix" >&2
    echo "Ladders received: tasks=[${TASKS[*]}] encoders=[${ENCODERS[*]}]" >&2
    echo "                  depths=[${DEPTHS[*]}] seeds=[${SEEDS[*]}]" >&2
    echo "If a ladder looks truncated, --export lost a comma-bearing value." >&2
    exit 1
fi

# Seed varies fastest, then depth, then encoder, then task. Adjacent array
# indices are therefore the same arm at different seeds, which is what you want
# when only part of the array gets scheduled.
SEED=${SEEDS[$((INDEX % N_SEEDS))]}
REST=$((INDEX / N_SEEDS))
DEPTH=${DEPTHS[$((REST % N_DEPTHS))]}
REST=$((REST / N_DEPTHS))
ENCODER=${ENCODERS[$((REST % N_ENCODERS))]}
TASK=${TASKS[$((REST / N_ENCODERS))]}

case "$ENCODER" in
    modumorph)       DEPTH_KEY="MODEL.TRANSFORMER.NLAYERS" ;;
    modumorph_rodri) DEPTH_KEY="MODEL.TRANSFORMER.RODRIGUES_BLOCKS" ;;
    *) echo "Unknown encoder: $ENCODER" >&2; exit 1 ;;
esac

CONFIG_FILE="configs/sweep/depth_${ENCODER}_${TASK}.yaml"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Config not found: $CONFIG_FILE" >&2
    exit 1
fi

# --------------------------------------------------------------------------- #
# Provenance.
#
# The Narval script refuses a dirty worktree. This sweep is run from an
# uncommitted tree on purpose, so instead of refusing we snapshot the tree: the
# commit it sits on, plus the full working diff. That is what makes a run
# reproducible without a commit.
# --------------------------------------------------------------------------- #
CURRENT_COMMIT=$(git rev-parse HEAD)
CURRENT_BRANCH=$(git branch --show-current)

: "${SCRATCH:?SCRATCH must be set by the cluster environment}"
VENV_DIR="${MANIMORPH_VENV:-$HOME/venvs/manimorph-rodri-py311}"
if [ ! -f "$VENV_DIR/.manimorph-ready" ] || [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "Verified environment not found: $VENV_DIR" >&2
    echo "Run scripts/cluster/setup_env.sh on a login node first." >&2
    exit 1
fi

OUTPUT_ROOT=${MANIMORPH_OUTPUT_ROOT:-$SCRATCH/manimorph-runs}
OUT_DIR="$OUTPUT_ROOT/$RUN_ID/$TASK/$ENCODER/d${DEPTH}/seed_$SEED"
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
        "$effective_rc" "$shell_rc" "$RUN_COMPLETED" \
        "${TERMINATION_SIGNAL:-none}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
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
git status --short --branch > "$OUT_DIR/git_status.txt"
git diff HEAD > "$OUT_DIR/worktree.diff"
{
    echo "run_id=$RUN_ID"
    echo "array_index=$INDEX"
    echo "task=$TASK"
    echo "encoder=$ENCODER"
    echo "depth=$DEPTH"
    echo "depth_key=$DEPTH_KEY"
    echo "seed=$SEED"
    echo "config=$CONFIG_FILE"
    echo "repo=$REPO_ROOT"
    echo "branch=$CURRENT_BRANCH"
    echo "commit=$CURRENT_COMMIT"
    echo "worktree_diff_sha256=$(sha256sum "$OUT_DIR/worktree.diff" | cut -d' ' -f1)"
    echo "hostname=$(hostname)"
    echo "slurm_job_id=${SLURM_JOB_ID:-unknown}"
    echo "slurm_array_job_id=${SLURM_ARRAY_JOB_ID:-unknown}"
    echo "gpu_request=${MANIMORPH_GRES:-unknown}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-unknown}"
    echo "slurm_job_gpus=${SLURM_JOB_GPUS:-unknown}"
    echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unknown}"
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT_DIR/provenance.env"

# Modules first, virtualenv last -- loading a module into an active env is the
# usual cause of ModuleNotFoundError on these clusters. No httpproxy on Nibi.
module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
source "$VENV_DIR/bin/activate"

export MUJOCO_GL=osmesa
export PYTHONUNBUFFERED=1
export WANDB_DIR="$OUT_DIR/wandb"
export WANDB_CONSOLE=off
export WANDB_DISABLE_CODE=true
export WANDB_DISABLE_GIT=true
export WANDB_IGNORE_GLOBS="*"
export WANDB_INIT_TIMEOUT="${WANDB_INIT_TIMEOUT:-300}"
export WANDB_JOB_TYPE="depth-sweep"
# Read back by _init_wandb() so the sweep axes land as flat W&B config fields.
export MANIMORPH_TASK="$TASK"
export MANIMORPH_ENCODER="$ENCODER"
export MANIMORPH_DEPTH="$DEPTH"
export MANIMORPH_GIT_COMMIT="$CURRENT_COMMIT"
export MANIMORPH_GIT_BRANCH="$CURRENT_BRANCH"
export WANDB_NAME="${ENCODER}-${TASK}-d${DEPTH}-s${SEED}"
export WANDB_RUN_GROUP="${RUN_ID}-${ENCODER}-${TASK}-d${DEPTH}"
export WANDB_TAGS="depth-sweep,$ENCODER,$TASK,d$DEPTH"

WANDB_MODE_REQUEST=${WANDB_MODE_OVERRIDE:-online}
EXTRA_OPTS=("$DEPTH_KEY" "$DEPTH")
case "$WANDB_MODE_REQUEST" in
    disabled) EXTRA_OPTS+=(LOGGING.USE_WANDB False); export WANDB_JOB_TYPE="disabled" ;;
    offline)  export WANDB_MODE=offline ;;
    online)   unset WANDB_MODE || true ;;
    *) echo "Invalid W&B mode: $WANDB_MODE_REQUEST" >&2; exit 1 ;;
esac

# Timing-probe override: shorten the run without editing the config, so the
# probe exercises exactly the code path the full sweep will.
if [ -n "${MANIMORPH_MAX_PAIRS:-}" ]; then
    EXTRA_OPTS+=(PPO.MAX_STATE_ACTION_PAIRS "$MANIMORPH_MAX_PAIRS")
fi

# Capacity override: restores the pilot-scale embedding width instead of the
# MIG-slice-shrunk 32 baked into configs/sweep/depth_*.yaml. Both widths move
# together because RodriguesSelfAttention's ctx_proj (rodrigues.py) and
# TransformerEncoderLayerResidual's ctx_proj (transformer.py) only bridge a
# mismatch between them -- they do not require one, and the sweep's whole
# point is comparing the two encoders at matched capacity.
if [ -n "${MANIMORPH_LIMB_EMBED_SIZE:-}" ]; then
    EXTRA_OPTS+=(MODEL.LIMB_EMBED_SIZE "$MANIMORPH_LIMB_EMBED_SIZE")
    EXTRA_OPTS+=(MODEL.TRANSFORMER.CONTEXT_EMBED_SIZE "$MANIMORPH_LIMB_EMBED_SIZE")
fi

cp "$VENV_DIR/requirements.freeze.txt" "$OUT_DIR/requirements.freeze.txt"
{
    echo "requested_gres=${MANIMORPH_GRES:-unknown}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-unknown}"
    echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unknown}"
    nvidia-smi -L
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} | tee "$OUT_DIR/gpu.txt"

echo "Run: $RUN_ID | task=$TASK encoder=$ENCODER depth=$DEPTH seed=$SEED"
echo "Depth override: $DEPTH_KEY $DEPTH"
echo "Git: $CURRENT_BRANCH @ $CURRENT_COMMIT (uncommitted diff captured)"
echo "Output: $OUT_DIR"
echo "W&B: personal entity / manimorph-rodri-depth ($WANDB_MODE_REQUEST)"

python -u tools/train_ppo.py \
    --cfg "$CONFIG_FILE" \
    RNG_SEED "$SEED" \
    OUT_DIR "$OUT_DIR" \
    DEVICE cuda:0 \
    "${EXTRA_OPTS[@]}"

RUN_COMPLETED=1
