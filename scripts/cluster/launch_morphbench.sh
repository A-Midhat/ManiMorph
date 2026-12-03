#!/bin/bash

# Submit a MorphBench task matrix: methods x seeds, one Slurm job each.
# Resources must be given explicitly; size them from sacct on a smoke job.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$REPO_ROOT"

METHODS=(manimorph manimorph_all_nodes modumorph metamorph manimorph_rodri)
SEEDS=(1409 2008 3296)

DRY_RUN=false
SMOKE=false
FILTER_METHOD=""
FILTER_SEED=""
TASK="reach"
CONTROL="joint"
HOME_POSE=""
RUN_ID=""
ACCOUNT="def-gberseth"
GRES=""
CPUS=""
MEM=""
TIME=""
EXCLUDE=""
WANDB_MODE_REQUEST="offline"
SEGMENTS=1

usage() {
    cat <<'EOF'
Usage: bash scripts/cluster/launch_morphbench.sh --gres G --cpus N --mem M --time T [options]

  --gres RESOURCE     Slurm GPU request (e.g. gpu:a100_3g.20gb:1), or "none"
  --cpus N            CPUs per job (32 env workers run 2 per CPU at 16)
  --mem SIZE          Memory per job (e.g. 8G)
  --time D-HH:MM:SS   Walltime per job
  --exclude NODES     Slurm nodes to avoid (e.g. a node with a broken GPU)
  --task NAMES        Comma-separated MorphBench tasks: reach (default), push, wipe;
                      several train one multi-task policy
  --control MODE      joint (default), cartesian (end-effector IK, MorphBench PR #5), or
                      mixed (one policy, every arm and task under both)
  --home-pose MODE    zero or manipulable (default: zero for joint, manipulable for cartesian)
  --method NAME       Any configs/morphbench/<NAME>.yaml (default: the five architectures above)
  --seed SEED         One of: 1409 2008 3296
  --run-id ID         Campaign identifier (default: morphbench-<task>_<utc>_<commit>)
  --account NAME      Slurm account (default: def-gberseth)
  --wandb-mode MODE   offline (default) or disabled
  --segments N        Chain N resumable jobs per run (default 1: one job, no resume)
  --smoke             Tiny training budget, first seed only
  --dry-run           Print the jobs without submitting

Set MANIMORPH_TRAIN_OPTS="KEY VALUE ..." to pass extra config overrides to every job.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --gres) GRES=$2; shift 2 ;;
        --cpus) CPUS=$2; shift 2 ;;
        --mem) MEM=$2; shift 2 ;;
        --time) TIME=$2; shift 2 ;;
        --exclude) EXCLUDE=$2; shift 2 ;;
        --task) TASK=$2; shift 2 ;;
        --control) CONTROL=$2; shift 2 ;;
        --home-pose) HOME_POSE=$2; shift 2 ;;
        --method) FILTER_METHOD=$2; shift 2 ;;
        --seed) FILTER_SEED=$2; shift 2 ;;
        --run-id) RUN_ID=$2; shift 2 ;;
        --account) ACCOUNT=$2; shift 2 ;;
        --wandb-mode) WANDB_MODE_REQUEST=$2; shift 2 ;;
        --segments) SEGMENTS=$2; shift 2 ;;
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
if ! [[ "$SEGMENTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--segments must be a positive integer" >&2
    exit 1
fi
RESUME=$([ "$SEGMENTS" -gt 1 ] && echo 1 || echo 0)
TASK_NAMES=()
IFS=, read -r -a TASK_LABELS <<< "$TASK"
for label in "${TASK_LABELS[@]}"; do
    case "$label" in
        reach) TASK_NAMES+=(MorphBenchReach) ;;
        push) TASK_NAMES+=(MorphBenchPush) ;;
        wipe) TASK_NAMES+=(MorphBenchWipe) ;;
        *) echo "Unknown task: $label" >&2; exit 1 ;;
    esac
done
# sbatch --export splits on commas, so task names travel joined by "+".
TASK_NAMES_JOINED=$(IFS=+; echo "${TASK_NAMES[*]}")
TASK_LABEL=${TASK//,/-}
[ "$CONTROL" = cartesian ] || [ "$CONTROL" = mixed ] && TASK_LABEL="${TASK_LABEL}-${CONTROL}"
[ "$CONTROL" = joint ] && [ "$HOME_POSE" = manipulable ] && TASK_LABEL="${TASK_LABEL}-home"
case "$CONTROL" in
    joint) HOME_POSE=${HOME_POSE:-zero} ;;
    cartesian|mixed) HOME_POSE=${HOME_POSE:-manipulable} ;;
    *) echo "Unknown control: $CONTROL" >&2; exit 1 ;;
esac
case "$HOME_POSE" in
    zero|manipulable) ;;
    *) echo "Unknown home pose: $HOME_POSE" >&2; exit 1 ;;
esac
if [ "$CONTROL" != joint ] && [ "$HOME_POSE" = zero ]; then
    echo "Cartesian control needs --home-pose manipulable (the zero posture is singular)" >&2
    exit 1
fi
if [ -n "$FILTER_METHOD" ] && [ ! -f "configs/morphbench/${FILTER_METHOD}.yaml" ]; then
    echo "Unknown method: $FILTER_METHOD" >&2
    exit 1
fi

COMMIT=$(git rev-parse HEAD)
RUN_ID=${RUN_ID:-morphbench-${TASK_LABEL}$([ "$SMOKE" = true ] && echo -smoke)_$(date -u +%Y%m%dT%H%M%SZ)_$(git rev-parse --short=10 HEAD)}
if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Run ID may contain only letters, numbers, dot, underscore and hyphen" >&2
    exit 1
fi

if [ "$DRY_RUN" = false ]; then
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "Refusing to submit from a dirty tracked worktree" >&2
        exit 1
    fi
    : "${SCRATCH:?run this on a cluster login node}"
    : "${MORPHBENCH_ROOT:?export MORPHBENCH_ROOT to the pinned MorphBench checkout}"
    if [ ! -f "$MORPHBENCH_ROOT/COMMIT" ]; then
        echo "MorphBench checkout has no COMMIT file: $MORPHBENCH_ROOT" >&2
        exit 1
    fi
fi

mkdir -p logs/submissions
MANIFEST="logs/submissions/${RUN_ID}.tsv"
# Per-method launches of one run share a manifest, so write the header only once.
if [ "$DRY_RUN" = false ] && [ ! -e "$MANIFEST" ]; then
    printf 'job_id\trun_id\tmethod\tseed\tgres\tcpus\tmem\ttime\n' > "$MANIFEST"
fi

SBATCH_RESOURCES=(--account "$ACCOUNT" --cpus-per-task "$CPUS" --mem "$MEM" --time "$TIME")
[ "$GRES" != "none" ] && SBATCH_RESOURCES+=(--gres "$GRES")
[ -n "$EXCLUDE" ] && SBATCH_RESOURCES+=(--exclude "$EXCLUDE")

[ -n "$FILTER_METHOD" ] && METHODS=("$FILTER_METHOD")
for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        [ -n "$FILTER_SEED" ] && [ "$seed" != "$FILTER_SEED" ] && continue
        [ "$SMOKE" = true ] && [ -z "$FILTER_SEED" ] && [ "$seed" != "${SEEDS[0]}" ] && continue
        config="configs/morphbench/${method}.yaml"
        prev=""
        for segment in $(seq 1 "$SEGMENTS"); do
            cmd=(sbatch --parsable "${SBATCH_RESOURCES[@]}" --job-name "mb-${TASK_LABEL}-${method}-s${seed}")
            # Each segment starts after the previous one ends, however it ended.
            [ -n "$prev" ] && cmd+=(--dependency "afterany:$prev")
            cmd+=(--export "ALL,MANIMORPH_REPO_ROOT=$REPO_ROOT,EXPECTED_GIT_COMMIT=$COMMIT,MANIMORPH_TASK=$TASK_LABEL,MANIMORPH_TASKS=$TASK_NAMES_JOINED,MANIMORPH_CONTROL=$CONTROL,MANIMORPH_HOME_POSE=$HOME_POSE,MANIMORPH_SMOKE=$([ "$SMOKE" = true ] && echo 1 || echo 0),MANIMORPH_RESUME=$RESUME,WANDB_MODE_REQUEST=$WANDB_MODE_REQUEST,MANIMORPH_TRAIN_OPTS=${MANIMORPH_TRAIN_OPTS:-}"
                  scripts/cluster/submit_morphbench_job.sh "$config" "$seed" "$RUN_ID")
            if [ "$DRY_RUN" = true ]; then
                echo "${cmd[*]}"
                prev="DRYRUN"
            else
                job_id=$("${cmd[@]}")
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$job_id" "$RUN_ID" "$method" "$seed" "$GRES" "$CPUS" "$MEM" "$TIME" >> "$MANIFEST"
                echo "Submitted $job_id: $method seed $seed segment $segment/$SEGMENTS"
                prev=$job_id
            fi
        done
    done
done
echo "Run ID: $RUN_ID"
