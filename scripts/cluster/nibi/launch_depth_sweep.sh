#!/bin/bash

# Submit the Rodrigues depth sweep on Nibi as a single Slurm array.
#
# Matrix: {door,lift} x {modumorph, modumorph_rodri} x depth {1,2,4,8,12}
#         x seeds {1409,2008,3296} = 60 jobs.
#
# Both arms walk the same depth ladder on purpose. Comparing a 1-layer
# transformer against a 12-block Rodrigues encoder would confound the encoder
# with its depth; running both ladders removes that.
#
# One array rather than a loop of sbatch calls: bursts of individual
# submissions make the scheduler unresponsive for every user on the cluster.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)
cd "$REPO_ROOT"

TASKS="${TASKS_OVERRIDE:-door,lift}"
ENCODERS="${ENCODERS_OVERRIDE:-modumorph,modumorph_rodri}"
DEPTHS="${DEPTHS_OVERRIDE:-1,2,4,8,12}"
SEEDS="${SEEDS_OVERRIDE:-1409,2008,3296}"
RUN_ID="${RUN_ID_OVERRIDE:-}"
GRES="${GRES_OVERRIDE:-gpu:nvidia_h100_80gb_hbm3_1g.10gb:1}"
CPUS_PER_TASK="${CPUS_PER_TASK_OVERRIDE:-5}"
MEM="${MEM_OVERRIDE:-16G}"
TIME_LIMIT="${TIME_OVERRIDE:-8:00:00}"
CONCURRENCY="${CONCURRENCY_OVERRIDE:-12}"
ACCOUNT="${ACCOUNT_OVERRIDE:-def-gberseth_gpu}"
WANDB_MODE_REQUEST="${WANDB_MODE_OVERRIDE:-online}"
MAX_PAIRS="${MAX_PAIRS_OVERRIDE:-}"
LIMB_EMBED_SIZE="${LIMB_EMBED_SIZE_OVERRIDE:-}"
DRY_RUN=false

usage() {
    cat <<'EOF'
Usage: bash scripts/cluster/nibi/launch_depth_sweep.sh [options]

  --dry-run             Print the matrix and the sbatch command; submit nothing
  --tasks LIST          Comma separated, default door,lift
  --encoders LIST       Comma separated, default modumorph,modumorph_rodri
  --depths LIST         Comma separated, default 1,2,4,8,12
  --seeds LIST          Comma separated, default 1409,2008,3296
  --run-id ID           Campaign identifier; default depth_<utc>_<shortsha>
  --max-pairs N         Override PPO.MAX_STATE_ACTION_PAIRS (timing probes)
  --limb-embed-size N   Override MODEL.LIMB_EMBED_SIZE and
                        MODEL.TRANSFORMER.CONTEXT_EMBED_SIZE together, back to
                        the pilot scale (64) instead of the MIG-slice-shrunk
                        32 baked into configs/sweep/depth_*.yaml. Needs a
                        bigger --gres than the 1g.10gb default.
  --time HH:MM:SS       Wall clock, default 8:00:00. Measured worst cell
                        (Door x rodri x d12) is 29.1 s/iter = 4.9 h at 5e6
                        pairs, so 8h leaves margin for contention. There is
                        no exact PPO resume: a timeout loses the run.
  --gres RESOURCE       Default gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
  --cpus-per-task N     Default 5. Measured 37% utilisation on 8 cores,
                        so the job is not CPU-bound.
  --mem SIZE            Default 16G (worst cell measured 6.1G MaxRSS)
  --concurrency N       Max simultaneously running array tasks, default 12
  --account NAME        Default def-gberseth_gpu
  --wandb-mode MODE     online, offline, or disabled
  --help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --tasks)         TASKS="${2:?--tasks requires a value}"; shift 2 ;;
        --tasks=*)       TASKS="${1#*=}"; shift ;;
        --encoders)      ENCODERS="${2:?--encoders requires a value}"; shift 2 ;;
        --encoders=*)    ENCODERS="${1#*=}"; shift ;;
        --depths)        DEPTHS="${2:?--depths requires a value}"; shift 2 ;;
        --depths=*)      DEPTHS="${1#*=}"; shift ;;
        --seeds)         SEEDS="${2:?--seeds requires a value}"; shift 2 ;;
        --seeds=*)       SEEDS="${1#*=}"; shift ;;
        --run-id)        RUN_ID="${2:?--run-id requires a value}"; shift 2 ;;
        --run-id=*)      RUN_ID="${1#*=}"; shift ;;
        --max-pairs)     MAX_PAIRS="${2:?--max-pairs requires a value}"; shift 2 ;;
        --max-pairs=*)   MAX_PAIRS="${1#*=}"; shift ;;
        --limb-embed-size)   LIMB_EMBED_SIZE="${2:?--limb-embed-size requires a value}"; shift 2 ;;
        --limb-embed-size=*) LIMB_EMBED_SIZE="${1#*=}"; shift ;;
        --time)          TIME_LIMIT="${2:?--time requires a value}"; shift 2 ;;
        --time=*)        TIME_LIMIT="${1#*=}"; shift ;;
        --gres)          GRES="${2:?--gres requires a value}"; shift 2 ;;
        --gres=*)        GRES="${1#*=}"; shift ;;
        --cpus-per-task) CPUS_PER_TASK="${2:?--cpus-per-task requires a value}"; shift 2 ;;
        --cpus-per-task=*) CPUS_PER_TASK="${1#*=}"; shift ;;
        --mem)           MEM="${2:?--mem requires a value}"; shift 2 ;;
        --mem=*)         MEM="${1#*=}"; shift ;;
        --concurrency)   CONCURRENCY="${2:?--concurrency requires a value}"; shift 2 ;;
        --concurrency=*) CONCURRENCY="${1#*=}"; shift ;;
        --account)       ACCOUNT="${2:?--account requires a value}"; shift 2 ;;
        --account=*)     ACCOUNT="${1#*=}"; shift ;;
        --wandb-mode)    WANDB_MODE_REQUEST="${2:?--wandb-mode requires a value}"; shift 2 ;;
        --wandb-mode=*)  WANDB_MODE_REQUEST="${1#*=}"; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

IFS=',' read -r -a TASK_LIST    <<< "$TASKS"
IFS=',' read -r -a ENCODER_LIST <<< "$ENCODERS"
IFS=',' read -r -a DEPTH_LIST   <<< "$DEPTHS"
IFS=',' read -r -a SEED_LIST    <<< "$SEEDS"

for value in "${DEPTH_LIST[@]}" "${SEED_LIST[@]}"; do
    if ! [[ "$value" =~ ^[0-9]+$ ]]; then
        echo "Depths and seeds must be integers, got: $value" >&2
        exit 1
    fi
done
for encoder in "${ENCODER_LIST[@]}"; do
    case "$encoder" in
        modumorph|modumorph_rodri) ;;
        *) echo "Unknown encoder: $encoder" >&2; exit 1 ;;
    esac
done
case "$WANDB_MODE_REQUEST" in
    online|offline|disabled) ;;
    *) echo "W&B mode must be online, offline, or disabled" >&2; exit 1 ;;
esac
if ! [[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
    echo "Concurrency must be a positive integer" >&2
    exit 1
fi
if [ -n "$LIMB_EMBED_SIZE" ] && ! [[ "$LIMB_EMBED_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "--limb-embed-size must be a positive integer" >&2
    exit 1
fi

# Every cell must have a config on disk before anything is submitted.
for task in "${TASK_LIST[@]}"; do
    for encoder in "${ENCODER_LIST[@]}"; do
        config="configs/sweep/depth_${encoder}_${task}.yaml"
        if [ ! -f "$config" ]; then
            echo "Required config missing: $config" >&2
            exit 1
        fi
    done
done

TOTAL=$(( ${#TASK_LIST[@]} * ${#ENCODER_LIST[@]} * ${#DEPTH_LIST[@]} * ${#SEED_LIST[@]} ))
GIT_COMMIT=$(git rev-parse HEAD)
GIT_SHORT=$(git rev-parse --short=10 HEAD)
GIT_BRANCH=$(git branch --show-current)
if [ -z "$RUN_ID" ]; then
    RUN_ID="depth_$(date -u +%Y%m%dT%H%M%SZ)_${GIT_SHORT}"
fi
if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Run ID may contain only letters, numbers, dot, underscore, and hyphen" >&2
    exit 1
fi

# This sweep is deliberately run from an uncommitted tree, so a dirty worktree
# is a warning rather than the hard refusal the Narval launcher uses. Each job
# writes `git diff HEAD` into its output directory, which is what keeps the run
# reproducible without a commit -- but only if the tree does not change while
# jobs are still pending.
DIRTY=false
if ! git diff --quiet || ! git diff --cached --quiet; then
    DIRTY=true
fi

MANIFEST="logs/submissions/${RUN_ID}.tsv"
CAMPAIGN_DIR="${MANIMORPH_OUTPUT_ROOT:-${SCRATCH:-}/manimorph-runs}/$RUN_ID"

echo "ManiMorph Rodrigues depth sweep (Nibi)"
echo "Run ID:        $RUN_ID"
echo "Git:           $GIT_BRANCH @ $GIT_COMMIT"
echo "Worktree:      $([ "$DIRTY" = true ] && echo 'DIRTY (diff captured per job)' || echo clean)"
echo "Tasks:         $TASKS"
echo "Encoders:      $ENCODERS"
echo "Depths:        $DEPTHS"
echo "Seeds:         $SEEDS"
echo "Account:       $ACCOUNT"
echo "GPU:           $GRES"
echo "CPUs / mem:    $CPUS_PER_TASK / $MEM"
echo "Time:          $TIME_LIMIT"
echo "Array:         0-$((TOTAL - 1))%$CONCURRENCY  ($TOTAL jobs)"
echo "W&B:           $WANDB_MODE_REQUEST -> personal entity / manimorph-rodri-depth"
[ -n "$MAX_PAIRS" ] && echo "Max pairs:     $MAX_PAIRS (override)"
[ -n "$LIMB_EMBED_SIZE" ] && echo "Embed size:    $LIMB_EMBED_SIZE (override, both LIMB and CONTEXT)"
echo "Output root:   $CAMPAIGN_DIR"
echo

# Print the decoded matrix using the same arithmetic the job script uses, so a
# --dry-run genuinely previews what each index will do.
printf '%6s  %-6s  %-16s  %6s  %6s  %s\n' index task encoder depth seed config
for (( i = 0; i < TOTAL; i++ )); do
    seed=${SEED_LIST[$(( i % ${#SEED_LIST[@]} ))]}
    rest=$(( i / ${#SEED_LIST[@]} ))
    depth=${DEPTH_LIST[$(( rest % ${#DEPTH_LIST[@]} ))]}
    rest=$(( rest / ${#DEPTH_LIST[@]} ))
    encoder=${ENCODER_LIST[$(( rest % ${#ENCODER_LIST[@]} ))]}
    task=${TASK_LIST[$(( rest / ${#ENCODER_LIST[@]} ))]}
    printf '%6s  %-6s  %-16s  %6s  %6s  %s\n' \
        "$i" "$task" "$encoder" "$depth" "$seed" "configs/sweep/depth_${encoder}_${task}.yaml"
done
echo

if [ "$DRY_RUN" = true ]; then
    echo "Dry run: nothing submitted."
    exit 0
fi

: "${SCRATCH:?SCRATCH is not set; run this from a Nibi login node}"
if ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch is unavailable; run this on a Slurm login node" >&2
    exit 1
fi
VENV_DIR="${MANIMORPH_VENV:-$HOME/venvs/manimorph-rodri-py311}"
if [ ! -f "$VENV_DIR/.manimorph-ready" ] || [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "Verified environment not found: $VENV_DIR" >&2
    echo "Run scripts/cluster/setup_env.sh on a login node first." >&2
    exit 1
fi
if [ "$WANDB_MODE_REQUEST" = "online" ] && [ ! -f "$HOME/.netrc" ]; then
    echo "W&B credential file is missing: ~/.netrc" >&2
    exit 1
fi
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
if [ "$DIRTY" = true ]; then
    echo "NOTE: submitting from a dirty worktree. Each job records git diff HEAD,"
    echo "      but do not edit tracked files while these jobs are pending --"
    echo "      pending jobs read the worktree at start time, not submit time."
    echo
fi

mkdir -p logs/submissions logs

EXPORTS="ALL"
EXPORTS+=",MANIMORPH_REPO_ROOT=$REPO_ROOT"
EXPORTS+=",MANIMORPH_VENV=$VENV_DIR"
EXPORTS+=",MANIMORPH_CAMPAIGN=$RUN_ID"
# Slurm splits --export on commas, so a comma INSIDE a value silently
# truncates it: MANIMORPH_TASKS=door,lift arrives as MANIMORPH_TASKS=door plus
# a bogus variable named `lift`. The ladders therefore travel colon-separated
# and the job script splits on ':'. The CLI stays comma-separated.
EXPORTS+=",MANIMORPH_TASKS=${TASKS//,/:}"
EXPORTS+=",MANIMORPH_ENCODERS=${ENCODERS//,/:}"
EXPORTS+=",MANIMORPH_DEPTHS=${DEPTHS//,/:}"
EXPORTS+=",MANIMORPH_SEEDS=${SEEDS//,/:}"
EXPORTS+=",MANIMORPH_GRES=$GRES"
EXPORTS+=",WANDB_MODE_OVERRIDE=$WANDB_MODE_REQUEST"
[ -n "$MAX_PAIRS" ] && EXPORTS+=",MANIMORPH_MAX_PAIRS=$MAX_PAIRS"
[ -n "$LIMB_EMBED_SIZE" ] && EXPORTS+=",MANIMORPH_LIMB_EMBED_SIZE=$LIMB_EMBED_SIZE"

if ! JOB_ID=$(sbatch \
    --account="$ACCOUNT" \
    --job-name="rodri-depth-$RUN_ID" \
    --array="0-$((TOTAL - 1))%$CONCURRENCY" \
    --time="$TIME_LIMIT" \
    --gres="$GRES" \
    --cpus-per-task="$CPUS_PER_TASK" \
    --mem="$MEM" \
    --export="$EXPORTS" \
    --parsable \
    scripts/cluster/nibi/submit_depth_sweep.sh); then
    echo "Array submission failed" >&2
    exit 1
fi
JOB_ID=${JOB_ID%%;*}

{
    printf 'array_job_id\trun_id\tindex\ttask\tencoder\tdepth\tseed\tconfig\tgres\tcpus\tmem\ttime\tcommit\tdirty\n'
    for (( i = 0; i < TOTAL; i++ )); do
        seed=${SEED_LIST[$(( i % ${#SEED_LIST[@]} ))]}
        rest=$(( i / ${#SEED_LIST[@]} ))
        depth=${DEPTH_LIST[$(( rest % ${#DEPTH_LIST[@]} ))]}
        rest=$(( rest / ${#DEPTH_LIST[@]} ))
        encoder=${ENCODER_LIST[$(( rest % ${#ENCODER_LIST[@]} ))]}
        task=${TASK_LIST[$(( rest / ${#ENCODER_LIST[@]} ))]}
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$JOB_ID" "$RUN_ID" "$i" "$task" "$encoder" "$depth" "$seed" \
            "configs/sweep/depth_${encoder}_${task}.yaml" \
            "$GRES" "$CPUS_PER_TASK" "$MEM" "$TIME_LIMIT" "$GIT_COMMIT" "$DIRTY"
    done
} > "$MANIFEST"

echo "Submitted array $JOB_ID with $TOTAL tasks"
echo "Manifest: $MANIFEST"
echo "Monitor:  sq"
echo "W&B:      https://wandb.ai/home (project manimorph-rodri-depth)"
