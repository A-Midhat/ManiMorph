#!/bin/bash

# Submit the Lift/Door architecture matrix: 4 methods x {door, lift} x
# {osc, jnt, mixed} x seeds. W&B defaults to offline; copy the run
# directories back and `wandb sync` from there once jobs finish.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$REPO_ROOT"

DRY_RUN=false
SMOKE=false
FILTER_METHOD=""
FILTER_TASK=""
FILTER_CONTROLLER_MODE=""
FILTER_SEED=""
GRES="${GRES_OVERRIDE:-}"
CPUS_PER_TASK="${CPUS_PER_TASK_OVERRIDE:-}"
ACCOUNT="${ACCOUNT_OVERRIDE:-def-gberseth}"
WANDB_MODE_REQUEST="${WANDB_MODE_OVERRIDE:-offline}"
WANDB_PROJECT_REQUEST="${WANDB_PROJECT_OVERRIDE:-ManiMorph-LiftDoor-Matrix}"
RUN_ID="${RUN_ID_OVERRIDE:-}"
NICE_STEP="${NICE_STEP_OVERRIDE:-1000}"
SMOKE_TIME_LIMIT="${SMOKE_TIME_LIMIT_OVERRIDE:-02:00:00}"
START_SPACING_MINUTES="${START_SPACING_MINUTES_OVERRIDE:-1}"
AFTEROK_JOB_IDS="${AFTEROK_JOB_IDS_OVERRIDE:-}"

usage() {
    cat <<'EOF'
Usage: bash scripts/cluster/launch_lift_door_matrix.sh [options]

Options:
  --dry-run                        Print the matrix without submitting jobs
  --smoke                          Submit one tiny update per cell, seed 1409 only
  --method NAME                    Restrict to one method (manimorph|modumorph|metamorph|manimorph_rodri)
  --task door|lift                 Restrict to one task
  --controller-mode osc|jnt|mixed  Restrict to one controller mode
  --seed SEED                      Restrict to one configured seed
  --run-id ID                      Campaign identifier shared by all submitted jobs
  --gres RESOURCE                  Slurm GPU request
  --cpus-per-task N                 CPU cores allocated to each job
  --account NAME                    Slurm allocation (default: def-gberseth)
  --start-spacing-minutes N         Stagger starts by N minutes from the first job
  --afterok JOB_IDS                  Start only after colon/comma-separated jobs succeed
  --wandb-mode MODE                 online, offline (default), or disabled
  --wandb-project PROJECT           W&B project name
  --help                            Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --smoke)
            SMOKE=true
            shift
            ;;
        --method)
            FILTER_METHOD="${2:?--method requires a value}"
            shift 2
            ;;
        --method=*)
            FILTER_METHOD="${1#*=}"
            shift
            ;;
        --task)
            FILTER_TASK="${2:?--task requires a value}"
            shift 2
            ;;
        --task=*)
            FILTER_TASK="${1#*=}"
            shift
            ;;
        --controller-mode)
            FILTER_CONTROLLER_MODE="${2:?--controller-mode requires a value}"
            shift 2
            ;;
        --controller-mode=*)
            FILTER_CONTROLLER_MODE="${1#*=}"
            shift
            ;;
        --seed)
            FILTER_SEED="${2:?--seed requires a value}"
            shift 2
            ;;
        --seed=*)
            FILTER_SEED="${1#*=}"
            shift
            ;;
        --run-id)
            RUN_ID="${2:?--run-id requires a value}"
            shift 2
            ;;
        --run-id=*)
            RUN_ID="${1#*=}"
            shift
            ;;
        --gres)
            GRES="${2:?--gres requires a value}"
            shift 2
            ;;
        --gres=*)
            GRES="${1#*=}"
            shift
            ;;
        --cpus-per-task)
            CPUS_PER_TASK="${2:?--cpus-per-task requires a value}"
            shift 2
            ;;
        --cpus-per-task=*)
            CPUS_PER_TASK="${1#*=}"
            shift
            ;;
        --account)
            ACCOUNT="${2:?--account requires a value}"
            shift 2
            ;;
        --account=*)
            ACCOUNT="${1#*=}"
            shift
            ;;
        --start-spacing-minutes)
            START_SPACING_MINUTES="${2:?--start-spacing-minutes requires a value}"
            shift 2
            ;;
        --start-spacing-minutes=*)
            START_SPACING_MINUTES="${1#*=}"
            shift
            ;;
        --afterok)
            AFTEROK_JOB_IDS="${2:?--afterok requires one or more job IDs}"
            shift 2
            ;;
        --afterok=*)
            AFTEROK_JOB_IDS="${1#*=}"
            shift
            ;;
        --wandb-mode)
            WANDB_MODE_REQUEST="${2:?--wandb-mode requires a value}"
            shift 2
            ;;
        --wandb-mode=*)
            WANDB_MODE_REQUEST="${1#*=}"
            shift
            ;;
        --wandb-project)
            WANDB_PROJECT_REQUEST="${2:?--wandb-project requires a value}"
            shift 2
            ;;
        --wandb-project=*)
            WANDB_PROJECT_REQUEST="${1#*=}"
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [ -z "$GRES" ]; then
    if [ "$SMOKE" = true ]; then
        GRES="gpu:a100_2g.10gb:1"
    else
        GRES="gpu:a100:1"
    fi
fi
if [ -z "$CPUS_PER_TASK" ]; then
    if [ "$SMOKE" = true ]; then
        CPUS_PER_TASK=8
    else
        CPUS_PER_TASK=16
    fi
fi

SEEDS=(1409 2008 3296 4177 5281)
TASKS=(door lift)
CONTROLLER_MODES=(osc jnt mixed)
METHODS=(manimorph modumorph metamorph manimorph_rodri)
declare -A DISPLAY_NAMES=(
    ["manimorph"]="ManiMorph"
    ["modumorph"]="ModuMorph"
    ["metamorph"]="MetaMorph"
    ["manimorph_rodri"]="ManiMorphRodri"
)

contains() {
    local needle=$1
    shift
    local value
    for value in "$@"; do
        if [ "$value" = "$needle" ]; then
            return 0
        fi
    done
    return 1
}

if [ -n "$FILTER_METHOD" ] && ! contains "$FILTER_METHOD" "${METHODS[@]}"; then
    echo "Unknown method: $FILTER_METHOD" >&2
    exit 1
fi
if [ -n "$FILTER_TASK" ] && ! contains "$FILTER_TASK" "${TASKS[@]}"; then
    echo "Task must be door or lift, got: $FILTER_TASK" >&2
    exit 1
fi
if [ -n "$FILTER_CONTROLLER_MODE" ] && ! contains "$FILTER_CONTROLLER_MODE" "${CONTROLLER_MODES[@]}"; then
    echo "Controller mode must be osc, jnt, or mixed, got: $FILTER_CONTROLLER_MODE" >&2
    exit 1
fi
if [ -n "$FILTER_SEED" ] && ! contains "$FILTER_SEED" "${SEEDS[@]}"; then
    echo "Unknown seed: $FILTER_SEED" >&2
    exit 1
fi
case "$WANDB_MODE_REQUEST" in
    online|offline|disabled) ;;
    *)
        echo "W&B mode must be online, offline, or disabled" >&2
        exit 1
        ;;
esac
if ! [[ "$NICE_STEP" =~ ^[0-9]+$ ]]; then
    echo "NICE_STEP_OVERRIDE must be a non-negative integer" >&2
    exit 1
fi
if ! [[ "$START_SPACING_MINUTES" =~ ^[0-9]+$ ]]; then
    echo "Start spacing must be a non-negative integer number of minutes" >&2
    exit 1
fi
AFTEROK_JOB_IDS=${AFTEROK_JOB_IDS//,/:}
if [ -n "$AFTEROK_JOB_IDS" ] && ! [[ "$AFTEROK_JOB_IDS" =~ ^[0-9]+(:[0-9]+)*$ ]]; then
    echo "After-ok dependencies must be numeric job IDs separated by colons or commas" >&2
    exit 1
fi
GLOBAL_DEPENDENCY=""
if [ -n "$AFTEROK_JOB_IDS" ]; then
    GLOBAL_DEPENDENCY="afterok:$AFTEROK_JOB_IDS"
fi
if ! [[ "$CPUS_PER_TASK" =~ ^[1-9][0-9]*$ ]]; then
    echo "CPUs per task must be a positive integer" >&2
    exit 1
fi
if [ "$SMOKE" = false ] && [ "$CPUS_PER_TASK" -lt 16 ]; then
    echo "Full runs require at least 16 CPUs for 32 envs with IN_SERIES=2" >&2
    exit 1
fi
if [ "$SMOKE" = false ]; then
    case "$GRES" in
        *1g.5gb*|*2g.10gb*|*3g.20gb*|*4g.20gb*)
            echo "Full runs require at least 32 GB VRAM; refusing MIG resource: $GRES" >&2
            exit 1
            ;;
    esac
fi

GIT_COMMIT=$(git rev-parse HEAD)
GIT_SHORT=$(git rev-parse --short=10 HEAD)
GIT_BRANCH=$(git branch --show-current)
if [ -z "$RUN_ID" ]; then
    PREFIX=liftdoor
    if [ "$SMOKE" = true ]; then
        PREFIX=liftdoor-smoke
    fi
    RUN_ID="${PREFIX}_$(date -u +%Y%m%dT%H%M%SZ)_${GIT_SHORT}"
fi
if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Run ID may contain only letters, numbers, dot, underscore, and hyphen" >&2
    exit 1
fi

CONFIG_DIR="configs/cluster"
SUBMIT_SCRIPT="scripts/cluster/submit_lift_door_job.sh"
if [ ! -x "$SUBMIT_SCRIPT" ]; then
    echo "Submit script missing or not executable: $SUBMIT_SCRIPT" >&2
    exit 1
fi

for method in "${METHODS[@]}"; do
    config="${CONFIG_DIR}/${method}.yaml"
    if [ ! -f "$config" ]; then
        echo "Required config missing: $config" >&2
        exit 1
    fi
done

if [ "$DRY_RUN" = false ]; then
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "Refusing to submit from a dirty tracked worktree. Commit the exact experiment tree first." >&2
        exit 1
    fi
    if [ -z "${SCRATCH:-}" ]; then
        echo "SCRATCH is not set; run this command from the cluster login node" >&2
        exit 1
    fi
    module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
    VENV_DIR="${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-icra27-py311}"
    if [ ! -f "$VENV_DIR/.manimorph-ready" ] || [ ! -x "$VENV_DIR/bin/python" ]; then
        echo "Verified environment not found: $VENV_DIR" >&2
        echo "Run scripts/cluster/setup_env.sh before submitting jobs." >&2
        exit 1
    fi
    if [ "$WANDB_MODE_REQUEST" = "online" ]; then
        "$VENV_DIR/bin/python" - <<'PY'
from pathlib import Path
import netrc

netrc_path = Path.home() / ".netrc"
if not netrc_path.is_file():
    raise RuntimeError("W&B credential file is missing: ~/.netrc")
if netrc_path.stat().st_mode & 0o077:
    raise RuntimeError("W&B credential file must not be group/world accessible: ~/.netrc")
auth = netrc.netrc(netrc_path).authenticators("api.wandb.ai")
if auth is None or not auth[2]:
    raise RuntimeError("No api.wandb.ai credential found in ~/.netrc")
print("W&B credential found; wandb.init will verify online access in the job")
PY
    fi
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "sbatch is unavailable; run this command on a Slurm login node" >&2
        exit 1
    fi
fi

mkdir -p logs/submissions
MANIFEST="logs/submissions/${RUN_ID}.tsv"

echo "ManiMorph Lift/Door matrix"
echo "Run ID:            $RUN_ID"
echo "Git:               $GIT_BRANCH @ $GIT_COMMIT"
echo "Method filter:     ${FILTER_METHOD:-all}"
echo "Task filter:       ${FILTER_TASK:-door then lift}"
echo "Controller filter: ${FILTER_CONTROLLER_MODE:-osc, jnt, mixed}"
echo "Seed filter:       ${FILTER_SEED:-all}"
echo "W&B:               $WANDB_PROJECT_REQUEST ($WANDB_MODE_REQUEST)"
echo "Account:           $ACCOUNT"
echo "GPU request:       $GRES"
echo "CPU request:       $CPUS_PER_TASK"
echo "Start spacing:     $START_SPACING_MINUTES minute(s)"
echo "After-ok gate:     ${GLOBAL_DEPENDENCY:-none}"
echo "Smoke:             $SMOKE"
if [ "$SMOKE" = true ]; then
    echo "Smoke time:        $SMOKE_TIME_LIMIT"
fi
echo "Dry run:           $DRY_RUN"

JOB_COUNT=0
BATCH_INDEX=0
SUBMITTED_JOBS=()
START_ANCHOR_JOB_ID=""

if [ "$DRY_RUN" = false ]; then
    CAMPAIGN_DIR="$SCRATCH/manimorph-runs/$RUN_ID"
    if [ -e "$MANIFEST" ]; then
        echo "Refusing to overwrite existing submission manifest: $MANIFEST" >&2
        echo "Choose a new --run-id." >&2
        exit 1
    fi
    if [ -e "$CAMPAIGN_DIR" ]; then
        echo "Refusing to reuse existing campaign output: $CAMPAIGN_DIR" >&2
        echo "Choose a new --run-id." >&2
        exit 1
    fi
    printf 'job_id\trun_id\tbatch\tseed\ttask\tcontroller_mode\tmethod\tconfig\tgres\tcpus_per_task\tnice\tstart_dependency\n' > "$MANIFEST"
fi

for seed in "${SEEDS[@]}"; do
    if [ -n "$FILTER_SEED" ] && [ "$seed" != "$FILTER_SEED" ]; then
        continue
    fi
    if [ "$SMOKE" = true ] && [ -z "$FILTER_SEED" ] && [ "$seed" != "${SEEDS[0]}" ]; then
        continue
    fi

    for task in "${TASKS[@]}"; do
        if [ -n "$FILTER_TASK" ] && [ "$task" != "$FILTER_TASK" ]; then
            continue
        fi

        for controller_mode in "${CONTROLLER_MODES[@]}"; do
            if [ -n "$FILTER_CONTROLLER_MODE" ] && [ "$controller_mode" != "$FILTER_CONTROLLER_MODE" ]; then
                continue
            fi

            nice_value=$((BATCH_INDEX * NICE_STEP))
            echo "Batch $BATCH_INDEX: seed=$seed task=$task controller_mode=$controller_mode nice=$nice_value"

            for method in "${METHODS[@]}"; do
                if [ -n "$FILTER_METHOD" ] && [ "$method" != "$FILTER_METHOD" ]; then
                    continue
                fi

                config="${CONFIG_DIR}/${method}.yaml"
                job_name="liftdoor-${DISPLAY_NAMES[$method]}-${task}-${controller_mode}-s${seed}"
                time_limit="4-00:00:00"
                smoke_value=0
                if [ "$SMOKE" = true ]; then
                    time_limit="$SMOKE_TIME_LIMIT"
                    smoke_value=1
                fi

                printf '  %-56s %s\n' "$job_name" "$config"
                if [ "$DRY_RUN" = true ]; then
                    JOB_COUNT=$((JOB_COUNT + 1))
                    continue
                fi

                start_dependency="$GLOBAL_DEPENDENCY"
                dependency_args=()
                if [ "$START_SPACING_MINUTES" -gt 0 ] && [ -n "$START_ANCHOR_JOB_ID" ]; then
                    start_delay=$((JOB_COUNT * START_SPACING_MINUTES))
                    spacing_dependency="after:${START_ANCHOR_JOB_ID}+${start_delay}"
                    if [ -n "$start_dependency" ]; then
                        start_dependency="${start_dependency},${spacing_dependency}"
                    else
                        start_dependency="$spacing_dependency"
                    fi
                fi
                if [ -n "$start_dependency" ]; then
                    dependency_args=(--dependency="$start_dependency")
                else
                    start_dependency="none"
                fi

                if ! JOB_ID=$(sbatch \
                    --job-name="$job_name" \
                    --account="$ACCOUNT" \
                    --time="$time_limit" \
                    --gres="$GRES" \
                    --cpus-per-task="$CPUS_PER_TASK" \
                    --mem="${MEM_OVERRIDE:-48G}" \
                    --nice="$nice_value" \
                    "${dependency_args[@]}" \
                    --export=ALL,MANIMORPH_REPO_ROOT="$REPO_ROOT",MANIMORPH_GRES="$GRES",MANIMORPH_CPUS_PER_TASK="$CPUS_PER_TASK",WANDB_MODE_OVERRIDE="$WANDB_MODE_REQUEST",WANDB_PROJECT_OVERRIDE="$WANDB_PROJECT_REQUEST",MANIMORPH_CAMPAIGN="$RUN_ID",MANIMORPH_METHOD="$method",MANIMORPH_SMOKE="$smoke_value",EXPECTED_GIT_COMMIT="$GIT_COMMIT",EXPECTED_GIT_BRANCH="$GIT_BRANCH" \
                    --parsable \
                    "$SUBMIT_SCRIPT" "$config" "$seed" "$task" "$controller_mode" "$RUN_ID"); then
                    echo "Submission failed for $job_name" >&2
                    exit 1
                fi
                if ! [[ "$JOB_ID" =~ ^[0-9]+([;].*)?$ ]]; then
                    echo "Unexpected sbatch response for $job_name: $JOB_ID" >&2
                    exit 1
                fi
                JOB_ID=${JOB_ID%%;*}

                SUBMITTED_JOBS+=("$JOB_ID:$job_name")
                if [ -z "$START_ANCHOR_JOB_ID" ]; then
                    START_ANCHOR_JOB_ID="$JOB_ID"
                fi
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                    "$JOB_ID" "$RUN_ID" "$BATCH_INDEX" "$seed" "$task" "$controller_mode" "$method" "$config" "$GRES" "$CPUS_PER_TASK" "$nice_value" "$start_dependency" >> "$MANIFEST"
                JOB_COUNT=$((JOB_COUNT + 1))
            done

            BATCH_INDEX=$((BATCH_INDEX + 1))
        done
    done
done

echo "Jobs in matrix: $JOB_COUNT"
if [ "$DRY_RUN" = true ]; then
    echo "No jobs submitted."
else
    echo "Submission manifest: $MANIFEST"
    echo "Monitor: squeue -u $USER"
    echo "W&B runs land offline under \$SCRATCH/manimorph-runs/$RUN_ID; copy them back and 'wandb sync' locally."
fi
