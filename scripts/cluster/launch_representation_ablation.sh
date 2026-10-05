#!/bin/bash

# Node-vs-late-fusion ablation, multi-robot multi-task (ModuMorph, OSC,
# configs/cluster/modumorph.yaml unmodified -- 5 robots x Door/Wipe/Lift).
# See docs/experiments/2026-10-05-node-vs-late-fusion.md.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$REPO_ROOT"

DRY_RUN=false
FILTER_REPRESENTATION=""
FILTER_SEED=""
GRES="${GRES_OVERRIDE:-gpu:a100:1}"
CPUS_PER_TASK="${CPUS_PER_TASK_OVERRIDE:-16}"
ACCOUNT="${ACCOUNT_OVERRIDE:-def-gberseth}"
WANDB_MODE_REQUEST="${WANDB_MODE_OVERRIDE:-offline}"
WANDB_PROJECT_REQUEST="${WANDB_PROJECT_OVERRIDE:-ManiMorph-NodeVsLateFusion}"
RUN_ID="${RUN_ID_OVERRIDE:-}"

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --representation) FILTER_REPRESENTATION="${2:?}"; shift 2 ;;
        --representation=*) FILTER_REPRESENTATION="${1#*=}"; shift ;;
        --seed) FILTER_SEED="${2:?}"; shift 2 ;;
        --seed=*) FILTER_SEED="${1#*=}"; shift ;;
        --run-id) RUN_ID="${2:?}"; shift 2 ;;
        --run-id=*) RUN_ID="${1#*=}"; shift ;;
        --gres) GRES="${2:?}"; shift 2 ;;
        --gres=*) GRES="${1#*=}"; shift ;;
        --account) ACCOUNT="${2:?}"; shift 2 ;;
        --account=*) ACCOUNT="${1#*=}"; shift ;;
        --help|-h)
            echo "Usage: bash scripts/cluster/launch_representation_ablation.sh [--dry-run] [--representation node|late_fusion] [--seed S] [--run-id ID] [--gres G] [--account A]"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

SEEDS=(1409 2008 3296 4177 5281)
REPRESENTATIONS=(node late_fusion)
CONFIG="configs/cluster/modumorph.yaml"
SUBMIT_SCRIPT="scripts/cluster/submit_representation_job.sh"

if [ -z "$RUN_ID" ]; then
    RUN_ID="repr_$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short=10 HEAD)"
fi

if [ "$DRY_RUN" = false ]; then
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "Refusing to submit from a dirty tracked worktree." >&2
        exit 1
    fi
    if [ -z "${SCRATCH:-}" ]; then
        echo "SCRATCH is not set; run this from the cluster login node" >&2
        exit 1
    fi
fi

GIT_COMMIT=$(git rev-parse HEAD)
GIT_BRANCH=$(git branch --show-current)
JOB_COUNT=0

for seed in "${SEEDS[@]}"; do
    [ -n "$FILTER_SEED" ] && [ "$seed" != "$FILTER_SEED" ] && continue
    for representation in "${REPRESENTATIONS[@]}"; do
        [ -n "$FILTER_REPRESENTATION" ] && [ "$representation" != "$FILTER_REPRESENTATION" ] && continue

        job_name="repr-modumorph-${representation}-s${seed}"
        echo "$job_name"
        if [ "$DRY_RUN" = true ]; then
            JOB_COUNT=$((JOB_COUNT + 1))
            continue
        fi

        sbatch \
            --job-name="$job_name" \
            --account="$ACCOUNT" \
            --gres="$GRES" \
            --cpus-per-task="$CPUS_PER_TASK" \
            --export=ALL,MANIMORPH_REPO_ROOT="$REPO_ROOT",WANDB_MODE_OVERRIDE="$WANDB_MODE_REQUEST",WANDB_PROJECT_OVERRIDE="$WANDB_PROJECT_REQUEST",MANIMORPH_CAMPAIGN="$RUN_ID",EXPECTED_GIT_COMMIT="$GIT_COMMIT",EXPECTED_GIT_BRANCH="$GIT_BRANCH" \
            "$SUBMIT_SCRIPT" "$CONFIG" "$seed" "$representation" "$RUN_ID"
        JOB_COUNT=$((JOB_COUNT + 1))
    done
done

echo "Jobs: $JOB_COUNT (dry_run=$DRY_RUN, run_id=$RUN_ID)"
