#!/bin/bash
# One bounded, full-shape resource/optimizer gate. No campaign submission.
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$REPO_ROOT"
CONFIG=${1:?Usage: launch_resource_gate.sh CONFIG SEED osc|jnt [--submit]}
SEED=${2:?Seed required}
CONTROLLER=${3:?Controller required}
MODE=${4:---dry-run}
[[ "$MODE" = --submit || "$MODE" = --dry-run ]] || exit 1
[[ "$SEED" =~ ^[0-9]+$ ]] || exit 1
[[ "$CONTROLLER" = osc || "$CONTROLLER" = jnt ]] || exit 1
[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 1; }
GRES=${GRES_OVERRIDE:-gpu:a100_3g.20gb:1}
CPUS_PER_TASK=${CPUS_PER_TASK_OVERRIDE:-}
MEM_REQUEST=${MEM_OVERRIDE:-}
source scripts/cluster/resource_profile.sh
configure_resources
IN_SERIES=${IN_SERIES_OVERRIDE:-8}
ITERATIONS=${GATE_ITERATIONS_OVERRIDE:-3}
[[ "$IN_SERIES" =~ ^[1-9][0-9]*$ ]] || exit 1
[[ "$ITERATIONS" =~ ^[1-9][0-9]*$ ]] || exit 1
if (( ITERATIONS > 10 )); then
    echo "Resource gate is limited to ten iterations" >&2; exit 1
fi
COMMIT=$(git rev-parse HEAD)
BRANCH=$(git branch --show-current)
RUN_ID="resource-$(date -u +%Y%m%dT%H%M%SZ)-${COMMIT:0:10}"
echo "$CONFIG seed=$SEED controller=$CONTROLLER"
echo "Full config rollout/minibatch sizes; $ITERATIONS iterations; IN_SERIES=$IN_SERIES"
echo "$GRES / $CPUS_PER_TASK CPUs / $MEM_REQUEST RAM / ${GATE_TIME_OVERRIDE:-01:00:00}"
WANDB_MODE_REQUEST=${WANDB_MODE_OVERRIDE:-disabled}
case "$WANDB_MODE_REQUEST" in
    online|offline|disabled) ;;
    *) echo "Invalid W&B mode" >&2; exit 1 ;;
esac
echo "W&B $WANDB_MODE_REQUEST. Gate completion is not campaign approval or proof of learning."
if [[ "$MODE" != --submit ]]; then exit 0; fi
git diff --quiet && git diff --cached --quiet || {
    echo "Commit the exact experiment tree first" >&2; exit 1;
}
git ls-files --error-unmatch "$CONFIG" >/dev/null
: "${SCRATCH:?Submit from the cluster}"
mkdir -p logs/submissions
export MANIMORPH_REPO_ROOT="$REPO_ROOT" MANIMORPH_GRES="$GRES"
export MANIMORPH_CPUS_PER_TASK="$CPUS_PER_TASK" MANIMORPH_IN_SERIES="$IN_SERIES"
export MANIMORPH_RESOURCE_GATE_ITERS="$ITERATIONS" MANIMORPH_SMOKE=0
export EXPECTED_GIT_COMMIT="$COMMIT" EXPECTED_GIT_BRANCH="$BRANCH"
export WANDB_MODE_OVERRIDE="$WANDB_MODE_REQUEST"
export WANDB_PROJECT_OVERRIDE=${WANDB_PROJECT_OVERRIDE:-ManiMorph-ObsV2-ResourceGates}
unset MANIMORPH_METHOD MANIMORPH_START_DEPENDENCY
JOB_ID=$(sbatch --parsable --job-name="resource-$CONTROLLER-s$SEED" \
    --time="${GATE_TIME_OVERRIDE:-01:00:00}" --gres="$GRES" \
    --cpus-per-task="$CPUS_PER_TASK" --mem="$MEM_REQUEST" \
    --export=ALL scripts/cluster/submit_job.sh "$CONFIG" "$SEED" "$CONTROLLER" "$RUN_ID")
JOB_ID=${JOB_ID%%;*}
[[ "$JOB_ID" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $JOB_ID" >&2; exit 1; }
printf 'job_id\trun_id\tconfig\tseed\tcontroller\tcommit\tgres\tcpus\tram\tin_series\titerations\n%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$JOB_ID" "$RUN_ID" "$CONFIG" "$SEED" "$CONTROLLER" "$COMMIT" "$GRES" \
    "$CPUS_PER_TASK" "$MEM_REQUEST" "$IN_SERIES" "$ITERATIONS" > "logs/submissions/$RUN_ID.tsv"
echo "Submitted job $JOB_ID; manifest logs/submissions/$RUN_ID.tsv"
