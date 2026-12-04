#!/bin/bash

# Submit the ICRA Q2 robosuite matrix: methods x controls (joint, osc, mixed) x seeds.
# Resources must be given explicitly; size them from sacct on a smoke job.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$REPO_ROOT"

METHODS=(manimorph manimorph_all_nodes modumorph metamorph)
CONTROLS=(mixed osc joint)
SEEDS=(1409 2008 3296)

DRY_RUN=false
SMOKE=false
FILTER_METHOD=""
FILTER_CONTROL=""
FILTER_SEED=""
RUN_ID=""
ACCOUNT="def-gberseth"
GRES=""
CPUS=""
MEM=""
TIME=""

usage() {
    cat <<'EOF'
Usage: bash scripts/cluster/launch_robosuite_q2.sh --gres G --cpus N --mem M --time T [options]

  --gres RESOURCE     Slurm GPU request (e.g. gpu:a100_3g.20gb:1)
  --cpus N            CPUs per job
  --mem SIZE          Memory per job
  --time D-HH:MM:SS   Walltime per job
  --method NAME       Any configs/robosuite_q2/<NAME>.yaml (default: all four)
  --control MODE      mixed, osc or joint (default: all three)
  --seed SEED         One of: 1409 2008 3296
  --run-id ID         Campaign identifier (default: robosuite-q2_<utc>_<commit>)
  --account NAME      Slurm account (default: def-gberseth)
  --smoke             Four full-size PPO iterations, first seed only
  --dry-run           Print the jobs without submitting
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --gres) GRES=$2; shift 2 ;;
        --cpus) CPUS=$2; shift 2 ;;
        --mem) MEM=$2; shift 2 ;;
        --time) TIME=$2; shift 2 ;;
        --method) FILTER_METHOD=$2; shift 2 ;;
        --control) FILTER_CONTROL=$2; shift 2 ;;
        --seed) FILTER_SEED=$2; shift 2 ;;
        --run-id) RUN_ID=$2; shift 2 ;;
        --account) ACCOUNT=$2; shift 2 ;;
        --smoke) SMOKE=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

for required in GRES CPUS MEM TIME; do
    if [ -z "${!required}" ]; then
        echo "--${required,,} is required" >&2
        usage >&2
        exit 1
    fi
done
if [ -n "$FILTER_METHOD" ] && [ ! -f "configs/robosuite_q2/${FILTER_METHOD}.yaml" ]; then
    echo "Unknown method: $FILTER_METHOD" >&2
    exit 1
fi

COMMIT=$(git rev-parse HEAD)
RUN_ID=${RUN_ID:-robosuite-q2$([ "$SMOKE" = true ] && echo -smoke)_$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short=10 HEAD)}
if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Run ID may contain only letters, numbers, dot, underscore and hyphen" >&2
    exit 1
fi
if [ "$DRY_RUN" = false ] && { ! git diff --quiet || ! git diff --cached --quiet; }; then
    echo "Refusing to submit from a dirty tracked worktree" >&2
    exit 1
fi

mkdir -p logs/submissions
MANIFEST="logs/submissions/${RUN_ID}.tsv"
[ "$DRY_RUN" = false ] && printf 'job_id\trun_id\tmethod\tcontrol\tseed\tgres\tcpus\tmem\ttime\n' > "$MANIFEST"

[ -n "$FILTER_METHOD" ] && METHODS=("$FILTER_METHOD")
[ -n "$FILTER_CONTROL" ] && CONTROLS=("$FILTER_CONTROL")
for seed in "${SEEDS[@]}"; do
    [ -n "$FILTER_SEED" ] && [ "$seed" != "$FILTER_SEED" ] && continue
    [ "$SMOKE" = true ] && [ -z "$FILTER_SEED" ] && [ "$seed" != "${SEEDS[0]}" ] && continue
    for method in "${METHODS[@]}"; do
        for control in "${CONTROLS[@]}"; do
            cmd=(sbatch --parsable --account "$ACCOUNT" --gres "$GRES" --cpus-per-task "$CPUS" --mem "$MEM"
                 --time "$TIME" --job-name "rq2-${control}-${method}-s${seed}"
                 --export "ALL,MANIMORPH_REPO_ROOT=$REPO_ROOT,EXPECTED_GIT_COMMIT=$COMMIT,MANIMORPH_CONTROL=$control,MANIMORPH_SMOKE=$([ "$SMOKE" = true ] && echo 1 || echo 0)"
                 scripts/cluster/submit_robosuite_q2_job.sh "configs/robosuite_q2/${method}.yaml" "$seed" "$RUN_ID")
            if [ "$DRY_RUN" = true ]; then
                echo "${cmd[*]}"
            else
                job_id=$("${cmd[@]}")
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$job_id" "$RUN_ID" "$method" "$control" "$seed" "$GRES" "$CPUS" "$MEM" "$TIME" >> "$MANIFEST"
                echo "Submitted $job_id: $method $control seed $seed"
            fi
        done
    done
done
echo "Run ID: $RUN_ID"
