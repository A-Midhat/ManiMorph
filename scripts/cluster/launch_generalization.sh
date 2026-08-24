#!/bin/bash

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$REPO_ROOT"

SOURCE_CAMPAIGN="icra27-full60m-a100-20260814T035945Z"
EVAL_CAMPAIGN=""
PROFILE="core"
FILTER_METHOD=""
FILTER_CONTROLLER=""
FILTER_SEED=""
DRY_RUN=false
SMOKE=false
EPISODES=""
NUM_ENVS=""
TIME_LIMIT="2-00:00:00"
MEMORY="32G"
CPUS=8
START_SPACING_MINUTES=1

usage() {
    cat <<'EOF'
Usage: bash scripts/cluster/launch_generalization.sh [options]

Options:
  --dry-run                  Print jobs without submission
  --smoke                    Two episodes over seven representative conditions per policy
  --source-campaign ID       Completed 60M training campaign
  --eval-campaign ID         Unique evaluation campaign identifier
  --profile NAME             core, paper, variation_full, dynamics_full, or kinematics_smoke
  --method NAME              Restrict to one method
  --controller osc|jnt       Restrict to one controller
  --seed SEED                Restrict to one training seed
  --episodes N               Override episodes per condition
  --num-envs N               Override parallel evaluation environments
  --time LIMIT               Slurm time limit
  --mem MEMORY               Slurm memory request
  --cpus N                   Slurm CPUs per job
  --start-spacing-minutes N  Stagger eligible start times
  --help                     Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --smoke) SMOKE=true; shift ;;
        --source-campaign) SOURCE_CAMPAIGN=${2:?}; shift 2 ;;
        --eval-campaign) EVAL_CAMPAIGN=${2:?}; shift 2 ;;
        --profile) PROFILE=${2:?}; shift 2 ;;
        --method) FILTER_METHOD=${2:?}; shift 2 ;;
        --controller) FILTER_CONTROLLER=${2:?}; shift 2 ;;
        --seed) FILTER_SEED=${2:?}; shift 2 ;;
        --episodes) EPISODES=${2:?}; shift 2 ;;
        --num-envs) NUM_ENVS=${2:?}; shift 2 ;;
        --time) TIME_LIMIT=${2:?}; shift 2 ;;
        --mem) MEMORY=${2:?}; shift 2 ;;
        --cpus) CPUS=${2:?}; shift 2 ;;
        --start-spacing-minutes) START_SPACING_MINUTES=${2:?}; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

METHODS=(manimorph manimorph_all_nodes modumorph metamorph pure_gnn manimorph_gnn manimorph_gcn)
CONTROLLERS=(osc jnt)
SEEDS=(1409 2008 3296 4177 5281 7331)
case "$PROFILE" in
    core|paper|variation_full|dynamics_full|kinematics_smoke) ;;
    *) echo "Unknown profile: $PROFILE" >&2; exit 1 ;;
esac
if [ "$PROFILE" = "kinematics_smoke" ] && [ "$SMOKE" = false ]; then
    echo "kinematics_smoke is experimental and may only be launched with --smoke" >&2
    exit 1
fi
if ! [[ "$CPUS" =~ ^[1-9][0-9]*$ ]] || ! [[ "$START_SPACING_MINUTES" =~ ^[0-9]+$ ]]; then
    echo "CPUs must be positive and start spacing must be non-negative" >&2
    exit 1
fi
if [ -n "$FILTER_CONTROLLER" ] && [ "$FILTER_CONTROLLER" != osc ] && [ "$FILTER_CONTROLLER" != jnt ]; then
    echo "Controller must be osc or jnt" >&2
    exit 1
fi

GIT_COMMIT=$(git rev-parse HEAD)
GIT_BRANCH=$(git branch --show-current)
GIT_SHORT=$(git rev-parse --short=10 HEAD)
if [ -z "$EVAL_CAMPAIGN" ]; then
    prefix="generalization-${PROFILE}"
    if [ "$SMOKE" = true ]; then
        prefix="generalization-${PROFILE}-smoke"
    fi
    EVAL_CAMPAIGN="${prefix}-$(date -u +%Y%m%dT%H%M%SZ)-${GIT_SHORT}"
fi
if ! [[ "$EVAL_CAMPAIGN" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Unsafe evaluation campaign ID: $EVAL_CAMPAIGN" >&2
    exit 1
fi

if [ "$SMOKE" = true ]; then
    EPISODES=${EPISODES:-2}
    NUM_ENVS=${NUM_ENVS:-2}
    TIME_LIMIT="02:00:00"
fi
NUM_ENVS=${NUM_ENVS:-8}
if [ "$NUM_ENVS" -gt "$CPUS" ]; then
    echo "num-envs ($NUM_ENVS) cannot exceed allocated CPUs ($CPUS)" >&2
    exit 1
fi

if [ "$DRY_RUN" = false ]; then
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "Refusing to submit from a dirty tracked worktree" >&2
        exit 1
    fi
    : "${SCRATCH:?SCRATCH must be set on the cluster}"
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "sbatch is unavailable" >&2
        exit 1
    fi
fi

mkdir -p logs/submissions
MANIFEST="logs/submissions/${EVAL_CAMPAIGN}.tsv"
printf 'index\tjob_id\tmethod\tcontroller\tseed\tprofile\tstart_time\n' > "$MANIFEST"

matches() {
    local filter=$1
    local value=$2
    [ -z "$filter" ] || [ "$filter" = "$value" ]
}

index=0
for seed in "${SEEDS[@]}"; do
    for controller in "${CONTROLLERS[@]}"; do
        for method in "${METHODS[@]}"; do
            matches "$FILTER_SEED" "$seed" || continue
            matches "$FILTER_CONTROLLER" "$controller" || continue
            matches "$FILTER_METHOD" "$method" || continue
            index=$((index + 1))
            start_offset=$(( (index - 1) * START_SPACING_MINUTES ))
            start_time="now"
            if [ "$start_offset" -gt 0 ]; then
                start_time="now+${start_offset}minutes"
            fi
            if [ "$DRY_RUN" = true ]; then
                printf '%03d  %-22s %-3s seed=%s profile=%s\n' \
                    "$index" "$method" "$controller" "$seed" "$PROFILE"
                continue
            fi

            export_args="ALL,MANIMORPH_REPO_ROOT=$REPO_ROOT"
            export_args+=",MANIMORPH_SOURCE_CAMPAIGN=$SOURCE_CAMPAIGN"
            export_args+=",MANIMORPH_EVAL_CAMPAIGN=$EVAL_CAMPAIGN"
            export_args+=",MANIMORPH_EVAL_PROFILE=$PROFILE"
            export_args+=",MANIMORPH_METHOD=$method"
            export_args+=",MANIMORPH_CONTROLLER=$controller"
            export_args+=",MANIMORPH_SEED=$seed"
            export_args+=",MANIMORPH_EVAL_NUM_ENVS=$NUM_ENVS"
            export_args+=",EXPECTED_GIT_COMMIT=$GIT_COMMIT"
            if [ -n "$EPISODES" ]; then
                export_args+=",MANIMORPH_EVAL_EPISODES=$EPISODES"
            fi
            if [ "$SMOKE" = true ]; then
                smoke_regex='^(novel_object_nominal__panda__ball__nominal__nominal|novel_object_nominal__panda__cylinder__nominal__nominal|seen_object_variation__panda__lift_cube__object_scale_factor__2|seen_object_variation__panda__door__door_hinge_damping_factor__4|seen_object_variation__panda__wipe__wipe_coverage__0p9|held_out_robot__sawyer__lift__nominal__nominal|trained_arm_dynamics__panda__lift__arm_mass_inertia_factor__1p5)$'
                export_args+=",MANIMORPH_EVAL_CONDITION_REGEX=$smoke_regex"
            fi

            job_id=$(sbatch --parsable \
                --job-name="ge-${method:0:8}-${controller}-s${seed}" \
                --time="$TIME_LIMIT" \
                --cpus-per-task="$CPUS" \
                --mem="$MEMORY" \
                --begin="$start_time" \
                --export="$export_args" \
                scripts/cluster/submit_generalization_eval.sh)
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$index" "$job_id" "$method" "$controller" "$seed" "$PROFILE" "$start_time" \
                >> "$MANIFEST"
            echo "Submitted $job_id: $method $controller seed=$seed"
        done
    done
done

echo "Evaluation campaign: $EVAL_CAMPAIGN"
echo "Source campaign:     $SOURCE_CAMPAIGN"
echo "Profile:             $PROFILE"
echo "Jobs in matrix:      $index"
echo "Git:                 $GIT_BRANCH @ $GIT_COMMIT"
echo "Manifest:            $MANIFEST"
