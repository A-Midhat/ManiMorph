#!/bin/bash
# ============================================================
# ManiMorph Cluster Experiment Launcher
# Submits all method x seed combinations as parallel SLURM jobs
#
# Usage:
#   bash scripts/cluster/launch_all.sh          # Submit all 21 jobs
#   bash scripts/cluster/launch_all.sh --dry-run # Preview without submitting
#   bash scripts/cluster/launch_all.sh --method manimorph  # Submit one method only
# ============================================================

set -e

DRY_RUN=false
FILTER_METHOD=""

for arg in "$@"; do
    case $arg in
        --dry-run) DRY_RUN=true ;;
        --method) shift; FILTER_METHOD=$2 ;;
        --method=*) FILTER_METHOD="${arg#*=}" ;;
    esac
done

# ── Configuration ──
SEEDS=(1409 2008 3296)
CONFIG_DIR="configs/cluster"
SUBMIT_SCRIPT="scripts/cluster/submit_job.sh"

# Method configs and display names
declare -A METHODS=(
    ["manimorph"]="ManiMorph"
    ["manimorph_gnn"]="ManiMorph-GNN"
    ["manimorph_gcn"]="ManiMorph-GCN"
    ["pure_gnn"]="PureGNN"
    ["metamorph"]="MetaMorph"
    ["modumorph"]="ModuMorph"
    ["manimorph_no_binobs"]="ManiMorph-NoBinObs"
)

# SLURM time limits per method (some may need more/less)
declare -A TIME_LIMITS=(
    ["manimorph"]="4-00:00:00"
    ["manimorph_gnn"]="4-00:00:00"
    ["manimorph_gcn"]="4-00:00:00"
    ["pure_gnn"]="3-12:00:00"
    ["metamorph"]="3-12:00:00"
    ["modumorph"]="4-00:00:00"
    ["manimorph_no_binobs"]="4-00:00:00"
)

mkdir -p logs

echo "============================================================"
echo "ManiMorph Cluster Experiment Launcher"
echo "============================================================"
echo ""
echo "Methods: ${!METHODS[@]}"
echo "Seeds:   ${SEEDS[@]}"
echo "Total:   $((${#METHODS[@]} * ${#SEEDS[@]})) jobs"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "*** DRY RUN — no jobs will be submitted ***"
    echo ""
fi

JOB_COUNT=0
SUBMITTED_JOBS=()

for method in "${!METHODS[@]}"; do
    # Filter if requested
    if [ -n "$FILTER_METHOD" ] && [ "$method" != "$FILTER_METHOD" ]; then
        continue
    fi

    display_name="${METHODS[$method]}"
    config="${CONFIG_DIR}/${method}.yaml"
    time_limit="${TIME_LIMITS[$method]}"

    if [ ! -f "$config" ]; then
        echo "[SKIP] Config not found: $config"
        continue
    fi

    for seed in "${SEEDS[@]}"; do
        job_name="${display_name}_s${seed}"
        out_dir="./output/CLUSTER_${display_name}_s${seed}"

        echo -n "  $job_name ($config, seed=$seed, time=$time_limit) ... "

        if [ "$DRY_RUN" = true ]; then
            echo "DRY RUN"
        else
            JOB_ID=$(sbatch \
                --job-name="$job_name" \
                --time="$time_limit" \
                --parsable \
                "$SUBMIT_SCRIPT" "$config" "$seed")
            echo "SUBMITTED (job $JOB_ID)"
            SUBMITTED_JOBS+=("$JOB_ID:$job_name")
        fi

        JOB_COUNT=$((JOB_COUNT + 1))
    done
done

echo ""
echo "============================================================"
echo "Submitted $JOB_COUNT jobs"
echo "============================================================"

if [ "$DRY_RUN" = false ] && [ ${#SUBMITTED_JOBS[@]} -gt 0 ]; then
    echo ""
    echo "Monitor with:"
    echo "  squeue -u \$USER"
    echo "  watch -n 30 'squeue -u \$USER'"
    echo ""
    echo "Cancel all:"
    echo "  scancel -u \$USER"
    echo ""
    echo "Job IDs:"
    for entry in "${SUBMITTED_JOBS[@]}"; do
        echo "  $entry"
    done
fi
