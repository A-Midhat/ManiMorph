#!/bin/bash

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$REPO_ROOT"

SOURCE_CAMPAIGN="icra27-full60m-a100-20260814T035945Z"
EVAL_CAMPAIGN=""
VIDEO_CAMPAIGN=""
PROFILE="core"
FILTER_METHOD=""
FILTER_CONTROLLER=""
FILTER_SEED=""
DRY_RUN=false
ATTEMPTS=10
TIME_LIMIT="1-00:00:00"
MEMORY="24G"
CPUS=4
START_SPACING_MINUTES=1

usage() {
    cat <<'EOF'
Usage: bash scripts/cluster/launch_generalization_videos.sh [options]

Options:
  --dry-run
  --source-campaign ID
  --eval-campaign ID          Required completed metric campaign
  --video-campaign ID         Unique video campaign identifier
  --profile NAME
  --method NAME
  --controller osc|jnt
  --seed SEED
  --attempts N                Maximum replay attempts per condition
  --time LIMIT
  --mem MEMORY
  --cpus N
  --start-spacing-minutes N
  --help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --source-campaign) SOURCE_CAMPAIGN=${2:?}; shift 2 ;;
        --eval-campaign) EVAL_CAMPAIGN=${2:?}; shift 2 ;;
        --video-campaign) VIDEO_CAMPAIGN=${2:?}; shift 2 ;;
        --profile) PROFILE=${2:?}; shift 2 ;;
        --method) FILTER_METHOD=${2:?}; shift 2 ;;
        --controller) FILTER_CONTROLLER=${2:?}; shift 2 ;;
        --seed) FILTER_SEED=${2:?}; shift 2 ;;
        --attempts) ATTEMPTS=${2:?}; shift 2 ;;
        --time) TIME_LIMIT=${2:?}; shift 2 ;;
        --mem) MEMORY=${2:?}; shift 2 ;;
        --cpus) CPUS=${2:?}; shift 2 ;;
        --start-spacing-minutes) START_SPACING_MINUTES=${2:?}; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [ -z "$EVAL_CAMPAIGN" ]; then
    echo "--eval-campaign is required" >&2
    exit 1
fi
if ! [[ "$ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Attempts must be a positive integer" >&2
    exit 1
fi
if ! [[ "$CPUS" =~ ^[1-9][0-9]*$ ]] || ! [[ "$START_SPACING_MINUTES" =~ ^[0-9]+$ ]]; then
    echo "CPUs must be positive and start spacing must be non-negative" >&2
    exit 1
fi
if [ -z "$VIDEO_CAMPAIGN" ]; then
    VIDEO_CAMPAIGN="videos-${PROFILE}-$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short=10 HEAD)"
fi
for campaign in "$SOURCE_CAMPAIGN" "$EVAL_CAMPAIGN" "$VIDEO_CAMPAIGN"; do
    if ! [[ "$campaign" =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "Unsafe campaign ID: $campaign" >&2
        exit 1
    fi
done

METHODS=(manimorph manimorph_all_nodes modumorph metamorph pure_gnn manimorph_gnn manimorph_gcn)
CONTROLLERS=(osc jnt)
SEEDS=(1409 2008 3296 4177 5281 7331)
GIT_COMMIT=$(git rev-parse HEAD)
VIDEO_REGEX='^(novel_object_nominal__panda__(ball|cylinder)__nominal__nominal|seen_object_variation__panda__lift_cube__object_scale_factor__2|seen_object_variation__panda__door__door_hinge_damping_factor__4|seen_object_variation__panda__wipe__wipe_coverage__0p9|held_out_robot__sawyer__(lift|door|wipe)__nominal__nominal)$'

if [ "$DRY_RUN" = false ]; then
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "Refusing to submit from a dirty tracked worktree" >&2
        exit 1
    fi
    : "${SCRATCH:?SCRATCH must be set}"
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "sbatch is unavailable" >&2
        exit 1
    fi
fi

mkdir -p logs/submissions
MANIFEST="logs/submissions/${VIDEO_CAMPAIGN}.tsv"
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
                printf '%03d  %-22s %-3s seed=%s\n' "$index" "$method" "$controller" "$seed"
                continue
            fi
            export_args="ALL,MANIMORPH_REPO_ROOT=$REPO_ROOT"
            export_args+=",MANIMORPH_SOURCE_CAMPAIGN=$SOURCE_CAMPAIGN"
            export_args+=",MANIMORPH_EVAL_CAMPAIGN=$EVAL_CAMPAIGN"
            export_args+=",MANIMORPH_VIDEO_CAMPAIGN=$VIDEO_CAMPAIGN"
            export_args+=",MANIMORPH_EVAL_PROFILE=$PROFILE"
            export_args+=",MANIMORPH_METHOD=$method"
            export_args+=",MANIMORPH_CONTROLLER=$controller"
            export_args+=",MANIMORPH_SEED=$seed"
            export_args+=",MANIMORPH_VIDEO_ATTEMPTS=$ATTEMPTS"
            export_args+=",MANIMORPH_VIDEO_CONDITION_REGEX=$VIDEO_REGEX"
            export_args+=",EXPECTED_GIT_COMMIT=$GIT_COMMIT"
            job_id=$(sbatch --parsable \
                --job-name="gv-${method:0:8}-${controller}-s${seed}" \
                --time="$TIME_LIMIT" \
                --cpus-per-task="$CPUS" \
                --mem="$MEMORY" \
                --begin="$start_time" \
                --export="$export_args" \
                scripts/cluster/submit_generalization_videos.sh)
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$index" "$job_id" "$method" "$controller" "$seed" "$PROFILE" "$start_time" \
                >> "$MANIFEST"
            echo "Submitted $job_id: $method $controller seed=$seed"
        done
    done
done

echo "Video campaign: $VIDEO_CAMPAIGN"
echo "Metric campaign: $EVAL_CAMPAIGN"
echo "Jobs in matrix: $index"
echo "Manifest: $MANIFEST"
