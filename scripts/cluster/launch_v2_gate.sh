#!/bin/bash

# Launch isolated seed-1409 V2 screening experiments. Dry-run is the default.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$REPO_ROOT"

GATE=""
SUBMIT=false
SMOKE=false
FILTER_CONTROLLER=""
FILTER_VARIANT=""
RUN_ID=""
WANDB_MODE_REQUEST="${WANDB_MODE_OVERRIDE:-disabled}"
WANDB_PROJECT_REQUEST="${WANDB_PROJECT_OVERRIDE:-ICRA27-ManiMorph-5R3T}"
WANDB_ENTITY_REQUEST="${WANDB_ENTITY_OVERRIDE:-alimidhat62-org}"
GRES="${GRES_OVERRIDE:-}"
CPUS_PER_TASK="${CPUS_PER_TASK_OVERRIDE:-}"
MEM_REQUEST="${MEM_OVERRIDE:-}"
FULL_TIME_LIMIT="${TIME_LIMIT_OVERRIDE:-3-00:00:00}"
DEPENDENCY=""

usage() {
    cat <<'EOF'
Usage: bash scripts/cluster/launch_v2_gate.sh --gate rescue|sampling [options]

The launcher only previews jobs unless --submit is provided.

Options:
  --gate NAME             Required: rescue or sampling
  --submit                Submit jobs after validation
  --smoke                 Use the tiny smoke budget from submit_job.sh
  --controller osc|jnt    Restrict to one controller
  --variant NAME          Restrict to one V2 variant
  --run-id ID             Explicit campaign identifier
  --wandb-mode MODE       online, offline, or disabled
  --gres RESOURCE         Override Slurm GPU request
  --cpus-per-task N       Override CPU request
  --dependency SPEC       Slurm dependency (afterok:<job-id>[:<job-id>...])
  --help                  Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --gate) GATE="${2:?--gate requires a value}"; shift 2 ;;
        --gate=*) GATE="${1#*=}"; shift ;;
        --submit) SUBMIT=true; shift ;;
        --smoke) SMOKE=true; shift ;;
        --controller) FILTER_CONTROLLER="${2:?--controller requires a value}"; shift 2 ;;
        --controller=*) FILTER_CONTROLLER="${1#*=}"; shift ;;
        --variant) FILTER_VARIANT="${2:?--variant requires a value}"; shift 2 ;;
        --variant=*) FILTER_VARIANT="${1#*=}"; shift ;;
        --run-id) RUN_ID="${2:?--run-id requires a value}"; shift 2 ;;
        --run-id=*) RUN_ID="${1#*=}"; shift ;;
        --wandb-mode) WANDB_MODE_REQUEST="${2:?--wandb-mode requires a value}"; shift 2 ;;
        --wandb-mode=*) WANDB_MODE_REQUEST="${1#*=}"; shift ;;
        --gres) GRES="${2:?--gres requires a value}"; shift 2 ;;
        --gres=*) GRES="${1#*=}"; shift ;;
        --cpus-per-task) CPUS_PER_TASK="${2:?--cpus-per-task requires a value}"; shift 2 ;;
        --cpus-per-task=*) CPUS_PER_TASK="${1#*=}"; shift ;;
        --dependency) DEPENDENCY="${2:?--dependency requires a value}"; shift 2 ;;
        --dependency=*) DEPENDENCY="${1#*=}"; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

case "$GATE" in
    rescue|sampling) ;;
    *) echo "--gate must be rescue or sampling" >&2; exit 1 ;;
esac
case "$FILTER_CONTROLLER" in
    ""|osc|jnt) ;;
    *) echo "--controller must be osc or jnt" >&2; exit 1 ;;
esac
case "$WANDB_MODE_REQUEST" in
    online|offline|disabled) ;;
    *) echo "--wandb-mode must be online, offline, or disabled" >&2; exit 1 ;;
esac

if [ -z "$GRES" ]; then
    if [ "$SMOKE" = true ]; then
        GRES="gpu:a100_2g.10gb:1"
    else
        GRES="gpu:a100:1"
    fi
fi
source "$REPO_ROOT/scripts/cluster/resource_profile.sh"
configure_resources
if [ "$SMOKE" = false ]; then
    export MANIMORPH_IN_SERIES=${MANIMORPH_IN_SERIES:-8}
fi
if ! [[ "$CPUS_PER_TASK" =~ ^[1-9][0-9]*$ ]]; then
    echo "CPUs per task must be a positive integer" >&2
    exit 1
fi
if [ -n "$DEPENDENCY" ] && ! [[ "$DEPENDENCY" =~ ^afterok:[0-9]+(:[0-9]+)*$ ]]; then
    echo "Dependency must use afterok:<job-id>[:<job-id>...]" >&2
    exit 1
fi
if [ "$SMOKE" = false ] && [ "$SUBMIT" = true ] &&
    [ "${MANIMORPH_RESOURCE_VALIDATED:-0}" != 1 ]; then
    echo "Run a matched full-shape resource gate first; then explicitly set MANIMORPH_RESOURCE_VALIDATED=1." >&2
    exit 1
fi

SEED=1409
CONTROLLERS=(osc jnt)

declare -a VARIANTS
declare -A BASE_METHOD
declare -A OVERRIDES

if [ "$GATE" = "rescue" ]; then
    VARIANTS=(
        pure_gnn_objnode
        manimorph_film_identity
        manimorph_beta
        modumorph_beta
        manimorph_batch10240
        modumorph_batch10240
    )
    BASE_METHOD[pure_gnn_objnode]="pure_gnn_objnode"
    BASE_METHOD[manimorph_film_identity]="manimorph"
    BASE_METHOD[manimorph_beta]="manimorph"
    BASE_METHOD[modumorph_beta]="modumorph"
    BASE_METHOD[manimorph_batch10240]="manimorph"
    BASE_METHOD[modumorph_batch10240]="modumorph"

    OVERRIDES[pure_gnn_objnode]=""
    OVERRIDES[manimorph_film_identity]="MODEL.TRANSFORMER.FILM_OUTPUT_ACTIVATION linear MODEL.TRANSFORMER.FILM_IDENTITY_INIT True"
    OVERRIDES[manimorph_beta]="MODEL.ACTION_DISTRIBUTION beta"
    OVERRIDES[modumorph_beta]="MODEL.ACTION_DISTRIBUTION beta"
    OVERRIDES[manimorph_batch10240]="PPO.BATCH_SIZE 10240"
    OVERRIDES[modumorph_batch10240]="PPO.BATCH_SIZE 10240"
else
    VARIANTS=(
        manimorph_earlyterm
        modumorph_earlyterm
        manimorph_episode_balance
        modumorph_episode_balance
        manimorph_success_deficit
        modumorph_success_deficit
    )
    BASE_METHOD[manimorph_earlyterm]="manimorph"
    BASE_METHOD[modumorph_earlyterm]="modumorph"
    BASE_METHOD[manimorph_episode_balance]="manimorph"
    BASE_METHOD[modumorph_episode_balance]="modumorph"
    BASE_METHOD[manimorph_success_deficit]="manimorph"
    BASE_METHOD[modumorph_success_deficit]="modumorph"

    COMMON="ROBOSUITE.TERMINATE_ON_SUCCESS True ROBOSUITE.SUCCESS_HOLD_STEPS 5"
    OVERRIDES[manimorph_earlyterm]="$COMMON ENV.TASK_SAMPLING uniform_random_strategy"
    OVERRIDES[modumorph_earlyterm]="$COMMON ENV.TASK_SAMPLING uniform_random_strategy"
    EXPOSURE_BALANCE="ENV.TASK_SAMPLING episode_length_balanced TASK_SAMPLING.UNIFORM_MIX 0.0 TASK_SAMPLING.MAX_WEIGHT_RATIO 1000000.0"
    OVERRIDES[manimorph_episode_balance]="$COMMON $EXPOSURE_BALANCE"
    OVERRIDES[modumorph_episode_balance]="$COMMON $EXPOSURE_BALANCE"
    OVERRIDES[manimorph_success_deficit]="$COMMON ENV.TASK_SAMPLING success_deficit"
    OVERRIDES[modumorph_success_deficit]="$COMMON ENV.TASK_SAMPLING success_deficit"
fi

if [ -n "$FILTER_VARIANT" ] && [ -z "${BASE_METHOD[$FILTER_VARIANT]+configured}" ]; then
    echo "Unknown $GATE variant: $FILTER_VARIANT" >&2
    exit 1
fi

GIT_COMMIT=$(git rev-parse HEAD)
GIT_BRANCH=$(git branch --show-current)
if [ -z "$RUN_ID" ]; then
    MODE=full
    if [ "$SMOKE" = true ]; then MODE=smoke; fi
    RUN_ID="v2-${GATE}-${MODE}-$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short=10 HEAD)"
fi
if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Unsafe run ID: $RUN_ID" >&2
    exit 1
fi

if [ "$SUBMIT" = true ]; then
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "Refusing to submit from a dirty tracked worktree" >&2
        exit 1
    fi
    : "${SCRATCH:?SCRATCH must be set on the cluster login node}"
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "sbatch is unavailable" >&2
        exit 1
    fi
fi

echo "V2 $GATE gate"
echo "Run ID:      $RUN_ID"
echo "Git:         $GIT_BRANCH @ $GIT_COMMIT"
echo "Seed:        $SEED"
echo "GPU / CPUs:  $GRES / $CPUS_PER_TASK"
echo "System RAM:  $MEM_REQUEST"
echo "Full time:   $FULL_TIME_LIMIT (requires measured throughput)"
echo "Smoke:       $SMOKE"
echo "Submit:      $SUBMIT"
echo "Dependency:  ${DEPENDENCY:-none}"

JOB_COUNT=0
MANIFEST="logs/submissions/${RUN_ID}.tsv"
if [ "$SUBMIT" = true ]; then
    mkdir -p logs/submissions
    if [ -e "$MANIFEST" ] || [ -e "$SCRATCH/manimorph-runs/$RUN_ID" ]; then
        echo "Run ID already exists: $RUN_ID" >&2
        exit 1
    fi
    printf 'job_id\trun_id\tseed\tcontroller\tvariant\tbase_config\tdependency\toverrides\n' > "$MANIFEST"
fi

for controller in "${CONTROLLERS[@]}"; do
    if [ -n "$FILTER_CONTROLLER" ] && [ "$controller" != "$FILTER_CONTROLLER" ]; then
        continue
    fi
    suffix=""
    if [ "$controller" = "jnt" ]; then suffix="_jnt"; fi

    for variant in "${VARIANTS[@]}"; do
        if [ -n "$FILTER_VARIANT" ] && [ "$variant" != "$FILTER_VARIANT" ]; then
            continue
        fi
        base_method=${BASE_METHOD[$variant]}
        config="configs/cluster/${base_method}${suffix}.yaml"
        if [ ! -f "$config" ]; then
            echo "Missing base config: $config" >&2
            exit 1
        fi
        read -r -a override_args <<< "${OVERRIDES[$variant]}"
        printf '  %-34s %-3s %s' "$variant" "$controller" "$config"
        if [ ${#override_args[@]} -gt 0 ]; then
            printf '  %s' "${OVERRIDES[$variant]}"
        fi
        printf '\n'

        if [ "$SUBMIT" = true ]; then
            time_limit="$FULL_TIME_LIMIT"
            smoke_value=0
            if [ "$SMOKE" = true ]; then
                time_limit="00:30:00"
                smoke_value=1
            fi
            job_name="v2-${variant}-${controller}-s${SEED}"
            export_spec="ALL,MANIMORPH_REPO_ROOT=$REPO_ROOT,MANIMORPH_GRES=$GRES,MANIMORPH_CPUS_PER_TASK=$CPUS_PER_TASK,WANDB_MODE_OVERRIDE=$WANDB_MODE_REQUEST,WANDB_PROJECT_OVERRIDE=$WANDB_PROJECT_REQUEST,WANDB_ENTITY_OVERRIDE=$WANDB_ENTITY_REQUEST,MANIMORPH_CAMPAIGN=$RUN_ID,MANIMORPH_METHOD=$variant,MANIMORPH_CONTROLLER=$controller,MANIMORPH_SMOKE=$smoke_value,MANIMORPH_START_DEPENDENCY=$DEPENDENCY,EXPECTED_GIT_COMMIT=$GIT_COMMIT,EXPECTED_GIT_BRANCH=$GIT_BRANCH"
            sbatch_args=(
                --parsable
                --job-name="$job_name"
                --time="$time_limit"
                --gres="$GRES"
                --cpus-per-task="$CPUS_PER_TASK"
                --mem="$MEM_REQUEST"
                --export="$export_spec"
            )
            if [ -n "$DEPENDENCY" ]; then
                sbatch_args+=(--dependency="$DEPENDENCY")
            fi
            JOB_ID=$(sbatch \
                "${sbatch_args[@]}" \
                scripts/cluster/submit_job.sh \
                "$config" "$SEED" "$controller" "$RUN_ID" \
                "${override_args[@]}")
            JOB_ID=${JOB_ID%%;*}
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$JOB_ID" "$RUN_ID" "$SEED" "$controller" "$variant" \
                "$config" "${DEPENDENCY:-none}" "${OVERRIDES[$variant]}" >> "$MANIFEST"
        fi
        JOB_COUNT=$((JOB_COUNT + 1))
    done
done

echo "Jobs in matrix: $JOB_COUNT"
if [ "$SUBMIT" = false ]; then
    echo "Preview only. Add --submit after smoke validation."
else
    echo "Submission manifest: $MANIFEST"
    echo "Monitor: squeue -u $USER"
fi
