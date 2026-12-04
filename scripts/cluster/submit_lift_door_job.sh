#!/bin/bash
#SBATCH --account=def-gberseth
#SBATCH --time=4-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --job-name=manimorph-liftdoor
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --signal=B:TERM@900

set -eEuo pipefail
export PYTHONDONTWRITEBYTECODE=1

REPO_ROOT=${MANIMORPH_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
if [ ! -e "$REPO_ROOT/.git" ]; then
    echo "ManiMorph repository not found: $REPO_ROOT" >&2
    echo "Submit through scripts/cluster/launch_lift_door_matrix.sh so MANIMORPH_REPO_ROOT is exported." >&2
    exit 1
fi
cd "$REPO_ROOT"
# The venv's editable install may point at another checkout.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

CONFIG_FILE=${1:-}
SEED=${2:-}
TASK=${3:-}
CONTROLLER_MODE=${4:-}
RUN_ID=${5:-${MANIMORPH_CAMPAIGN:-}}

if [ -z "$CONFIG_FILE" ] || [ -z "$SEED" ] || [ -z "$TASK" ] || [ -z "$CONTROLLER_MODE" ] || [ -z "$RUN_ID" ]; then
    echo "Usage: sbatch submit_lift_door_job.sh <config.yaml> <seed> <door|lift|wipe|mrmt> <osc|jnt|mixed> <run-id>" >&2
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
case "$TASK" in
    door|lift|wipe) ;;
    mrmt)
        # Multi-robot multi-task: the config's own ROBOSUITE block (5 robots x
        # Door/Wipe/Lift, all OSC_POSE) is used as is.
        if [ "$CONTROLLER_MODE" != "osc" ]; then
            echo "Task mrmt uses the config's controllers and only accepts controller mode osc: $CONTROLLER_MODE" >&2
            exit 1
        fi
        ;;
    *)
        echo "Task must be door, lift, wipe, or mrmt: $TASK" >&2
        exit 1
        ;;
esac
case "$CONTROLLER_MODE" in
    osc|jnt|mixed) ;;
    *)
        echo "Controller mode must be osc, jnt, or mixed: $CONTROLLER_MODE" >&2
        exit 1
        ;;
esac
if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Unsafe run ID: $RUN_ID" >&2
    exit 1
fi

METHOD=${MANIMORPH_METHOD:-$(basename "$CONFIG_FILE" .yaml)}
ALGO=${MANIMORPH_ALGO:-ppo}
case "$ALGO" in
    ppo) ALGO_SUFFIX="" ;;
    ppoplus) ALGO_SUFFIX="-ppoplus" ;;
    reppo) ALGO_SUFFIX="-reppo" ;;
    *)
        echo "MANIMORPH_ALGO must be ppo, ppoplus or reppo: $ALGO" >&2
        exit 1
        ;;
esac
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
OUT_DIR="$OUTPUT_ROOT/$RUN_ID/$TASK/$CONTROLLER_MODE/$METHOD/seed_$SEED"
# MANIMORPH_RESUME=1: the run may continue across jobs. A later job of the same
# run reuses OUT_DIR and starts from OUT_DIR/resume.pt (metamorph/algos/ppo/resume.py);
# the trainer saves that file periodically and on the TERM that Slurm sends
# 15 min before the time limit (--signal above), then exits 3 = paused.
RESUME_MODE=${MANIMORPH_RESUME:-0}
if [ -e "$OUT_DIR" ]; then
    if [ "$RESUME_MODE" = "1" ] && [ ! -e "$OUT_DIR/COMPLETED" ]; then
        echo "Resuming in existing output: $OUT_DIR"
    else
        echo "Refusing to overwrite existing output: $OUT_DIR" >&2
        exit 1
    fi
fi
# Slurm's own log directory. Relative to the checkout by default; clusters where
# $HOME is read-only on compute nodes (Trillium) point it into $SCRATCH and pass
# matching --output/--error at submission.
LOGS_DIR=${MANIMORPH_LOGS_DIR:-logs}
mkdir -p "$(dirname "$OUT_DIR")" "$LOGS_DIR"
mkdir -p "$OUT_DIR"

RUN_COMPLETED=0
RUN_PAUSED=0
TERMINATION_SIGNAL=""
TRAIN_PID=""

on_signal() {
    TERMINATION_SIGNAL=$1
    if [ -n "$TRAIN_PID" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
        # Hand the signal to the trainer and let it finish the iteration and
        # write the resume file; the wait below collects its exit code.
        kill -TERM "$TRAIN_PID" 2>/dev/null || true
        return
    fi
    exit "$2"
}

on_exit() {
    local shell_rc=$?
    local effective_rc=$shell_rc
    local completed=false
    trap - EXIT

    if [ "$shell_rc" -eq 0 ] && [ "$RUN_COMPLETED" -eq 1 ]; then
        completed=true
    elif [ "$shell_rc" -eq 0 ] && [ "$RUN_PAUSED" -eq 1 ]; then
        completed=false
    elif [ "$effective_rc" -eq 0 ]; then
        effective_rc=1
    fi

    rm -f "$OUT_DIR/RUNNING" "$OUT_DIR/COMPLETED" "$OUT_DIR/FAILED" "$OUT_DIR/PAUSED"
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
    elif [ "$RUN_PAUSED" -eq 1 ]; then
        touch "$OUT_DIR/PAUSED"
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
    echo "task=$TASK"
    echo "controller_mode=$CONTROLLER_MODE"
    echo "seed=$SEED"
    echo "config=$CONFIG_FILE"
    echo "repo=$REPO_ROOT"
    echo "branch=$CURRENT_BRANCH"
    echo "commit=$CURRENT_COMMIT"
    echo "hostname=$(hostname)"
    echo "slurm_job_id=${SLURM_JOB_ID:-unknown}"
    echo "gpu_request=${MANIMORPH_GRES:-unknown}"
    echo "cpu_request=${MANIMORPH_CPUS_PER_TASK:-unknown}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-unknown}"
    echo "slurm_job_gpus=${SLURM_JOB_GPUS:-unknown}"
    echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unknown}"
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "command=$0 $*"
} > "$OUT_DIR/provenance.env"
git status --short --branch > "$OUT_DIR/git_status.txt"

WANDB_MODE_REQUEST=${WANDB_MODE_OVERRIDE:-offline}

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
if [ "$WANDB_MODE_REQUEST" = "online" ]; then
    module load httpproxy/1.0
    if ! curl --silent --show-error --max-time 15 --output /dev/null https://api.wandb.ai; then
        echo "W&B endpoint is unreachable from the compute node through httpproxy/1.0" >&2
        exit 1
    fi
    echo "W&B compute-node network path verified"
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
export MANIMORPH_METHOD="$METHOD"
export MANIMORPH_CAMPAIGN="$RUN_ID"
export MANIMORPH_GIT_COMMIT="$CURRENT_COMMIT"
export MANIMORPH_GIT_BRANCH="$CURRENT_BRANCH"
export WANDB_NAME="${METHOD}-${TASK}-${CONTROLLER_MODE}${ALGO_SUFFIX}-s${SEED}"
export WANDB_RUN_GROUP="${RUN_ID}-${METHOD}-${TASK}-${CONTROLLER_MODE}${ALGO_SUFFIX}"

WANDB_PROJECT_REQUEST=${WANDB_PROJECT_OVERRIDE:-ManiMorph-LiftDoor-Matrix}
SMOKE_MODE=${MANIMORPH_SMOKE:-0}
export WANDB_PROJECT="$WANDB_PROJECT_REQUEST"

# Fixed robot set and ordering across every cell, so node/edge structure stays
# comparable. Mixed splits 3 OSC_POSE / 2 JOINT_VELOCITY, held constant across
# seeds and methods rather than re-randomized per run.
TRAINING_MORPHOLOGIES_OVERRIDE='["Panda","UR5e","Kinova3","IIWA","Jaco"]'
case "$TASK" in
    door) ENV_NAMES_OVERRIDE='["Door","Door","Door","Door","Door"]' ;;
    lift) ENV_NAMES_OVERRIDE='["Lift","Lift","Lift","Lift","Lift"]' ;;
    wipe) ENV_NAMES_OVERRIDE='["Wipe","Wipe","Wipe","Wipe","Wipe"]' ;;
esac
case "$CONTROLLER_MODE" in
    osc)   CONTROLLERS_OVERRIDE='["OSC_POSE","OSC_POSE","OSC_POSE","OSC_POSE","OSC_POSE"]' ;;
    jnt)   CONTROLLERS_OVERRIDE='["JOINT_VELOCITY","JOINT_VELOCITY","JOINT_VELOCITY","JOINT_VELOCITY","JOINT_VELOCITY"]' ;;
    mixed) CONTROLLERS_OVERRIDE='["OSC_POSE","JOINT_VELOCITY","OSC_POSE","JOINT_VELOCITY","OSC_POSE"]' ;;
esac

EXTRA_OPTS=(LOGGING.PROJECT "$WANDB_PROJECT_REQUEST")
if [ "$TASK" != "mrmt" ]; then
    EXTRA_OPTS+=(
        ROBOSUITE.TRAINING_MORPHOLOGIES "$TRAINING_MORPHOLOGIES_OVERRIDE"
        ROBOSUITE.ENV_NAMES "$ENV_NAMES_OVERRIDE"
        ROBOSUITE.CONTROLLERS "$CONTROLLERS_OVERRIDE"
    )
fi
# Jaco's default three-finger hand lifts the cube only from an off-centre
# approach the Lift reward never rewards; a parallel gripper on the Jaco slot
# (5th of each five-robot block) removes that. Wipe ignores it (WipingGripper).
if [ -n "${MANIMORPH_JACO_GRIPPER:-}" ]; then
    j="\"$MANIMORPH_JACO_GRIPPER\""
    if [ "$TASK" = "mrmt" ]; then
        GRIPPER_TYPES_OVERRIDE="[None,None,None,None,$j,None,None,None,None,$j,None,None,None,None,$j]"
    else
        GRIPPER_TYPES_OVERRIDE="[None,None,None,None,$j]"
    fi
    EXTRA_OPTS+=(ROBOSUITE.GRIPPER_TYPES "$GRIPPER_TYPES_OVERRIDE")
fi
if [ "$ALGO" = "ppoplus" ]; then
    EXTRA_OPTS+=(PPO_PLUS.ENABLED True)
fi
# REPPO's KL trust region compares the rollout policy with the updated one on the
# same input, so the embedding dropout has to be off for that KL to be meaningful.
# MANIMORPH_EXTRA_OPTS can turn it back on for the dropout check.
if [ "$ALGO" = "reppo" ]; then
    EXTRA_OPTS+=(REPPO.ENABLED True MODEL.TRANSFORMER.EMBEDDING_DROPOUT False)
fi
# Generic escape hatch for one-off diagnostics (e.g. a timing run's reduced
# budget) that do not warrant their own named override. Space-separated
# key/value pairs, appended as-is to the yacs CLI override list.
if [ -n "${MANIMORPH_EXTRA_OPTS:-}" ]; then
    read -ra _extra <<< "$MANIMORPH_EXTRA_OPTS"
    EXTRA_OPTS+=("${_extra[@]}")
fi
# Same, read from a file (one or more whitespace-separated KEY VALUE pairs). Trillium's
# sbatch wrapper rejects long --export strings, so overrides go through a file there.
if [ -n "${MANIMORPH_EXTRA_OPTS_FILE:-}" ]; then
    if [ ! -f "$MANIMORPH_EXTRA_OPTS_FILE" ]; then
        echo "MANIMORPH_EXTRA_OPTS_FILE not found: $MANIMORPH_EXTRA_OPTS_FILE" >&2
        exit 1
    fi
    read -ra _extra_file <<< "$(tr '\n' ' ' < "$MANIMORPH_EXTRA_OPTS_FILE")"
    EXTRA_OPTS+=("${_extra_file[@]}")
    cp "$MANIMORPH_EXTRA_OPTS_FILE" "$OUT_DIR/extra_opts.txt"
fi
case "$WANDB_MODE_REQUEST" in
    disabled)
        EXTRA_OPTS+=(LOGGING.USE_WANDB False)
        export WANDB_JOB_TYPE="disabled"
        ;;
    offline)
        export WANDB_MODE=offline
        export WANDB_JOB_TYPE="train"
        ;;
    online)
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
    export WANDB_TAGS="smoke,$METHOD,$TASK,$CONTROLLER_MODE,$ALGO"
else
    export WANDB_TAGS="full,$METHOD,$TASK,$CONTROLLER_MODE,$ALGO"
fi

cp "$VENV_DIR/requirements.freeze.txt" "$OUT_DIR/requirements.freeze.txt"
{
    echo "requested_gres=${MANIMORPH_GRES:-unknown}"
    echo "requested_cpus_per_task=${MANIMORPH_CPUS_PER_TASK:-unknown}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-unknown}"
    echo "slurm_job_gpus=${SLURM_JOB_GPUS:-unknown}"
    echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unknown}"
    nvidia-smi -L
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} | tee "$OUT_DIR/gpu.txt"

echo "Run: $RUN_ID | method=$METHOD task=$TASK controller_mode=$CONTROLLER_MODE seed=$SEED"
echo "Git: $CURRENT_BRANCH @ $CURRENT_COMMIT"
echo "Output: $OUT_DIR"
echo "W&B: $WANDB_PROJECT_REQUEST ($WANDB_MODE_REQUEST)"

if [ "$RESUME_MODE" = "1" ]; then
    EXTRA_OPTS+=(PPO.RESUME True)
fi

# Run the trainer as a child so a TERM to this shell can be forwarded to it
# (bash defers traps while a foreground command runs).
set +e
python -u tools/train_ppo.py \
    --cfg "$CONFIG_FILE" \
    RNG_SEED "$SEED" \
    OUT_DIR "$OUT_DIR" \
    DEVICE cuda:0 \
    "${EXTRA_OPTS[@]}" &
TRAIN_PID=$!
wait "$TRAIN_PID"
TRAIN_RC=$?
while kill -0 "$TRAIN_PID" 2>/dev/null; do
    # `wait` returned early because of the trap; collect the real exit code.
    wait "$TRAIN_PID"
    TRAIN_RC=$?
done
set -e
TRAIN_PID=""

if [ "$TRAIN_RC" -eq 3 ] && [ "$RESUME_MODE" = "1" ]; then
    RUN_PAUSED=1
    echo "Paused: resume file written in $OUT_DIR; submit the next segment with MANIMORPH_RESUME=1"
    exit 0
elif [ "$TRAIN_RC" -ne 0 ]; then
    exit "$TRAIN_RC"
fi

RUN_COMPLETED=1
