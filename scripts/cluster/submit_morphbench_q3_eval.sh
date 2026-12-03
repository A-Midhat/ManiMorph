#!/bin/bash
#SBATCH --account=def-gberseth
#SBATCH --job-name=mb-q3-eval
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Evaluate one finished run on push (box size, density, friction) or wipe (board
# friction, board height, marker count) with one object property changed at a time;
# writes <run_dir>/eval_q3/<setting>.csv and skips settings already done. Resources
# come from the sbatch command line:
#   sbatch --cpus-per-task 8 --mem 8G --time 3:00:00 --gres gpu:... \
#       --export ALL,MORPHBENCH_ROOT=... scripts/cluster/submit_morphbench_q3_eval.sh <run_dir> [push|wipe]

set -eEuo pipefail
export PYTHONDONTWRITEBYTECODE=1

RUN_DIR=${1:?Usage: submit_morphbench_q3_eval.sh <run_dir> [push|wipe]}
TASK=${2:-push}
[ -f "$RUN_DIR/COMPLETED" ] || { echo "Run has not completed: $RUN_DIR" >&2; exit 1; }
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
: "${MORPHBENCH_ROOT:?MORPHBENCH_ROOT must point at the pinned MorphBench checkout}"
VENV_DIR="${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-morphbench-py311}"

# Each setting is one morphbench_eval.py flag and its value; the nominal setting re-runs the
# unperturbed task under the same evaluator.
case "$TASK" in
    push)
        TASK_NAME=MorphBenchPush
        SETTINGS=(
            "--box_scale 0.5" "--box_scale 0.75" "--box_scale 1" "--box_scale 1.25" "--box_scale 1.5"
            "--box_density_scale 0.5" "--box_density_scale 2" "--box_density_scale 4"
            "--box_friction_scale 0.5" "--box_friction_scale 2" "--box_friction_scale 4"
        ) ;;
    wipe)
        TASK_NAME=MorphBenchWipe
        SETTINGS=(
            "--board_friction_scale 1"
            "--board_friction_scale 0.5" "--board_friction_scale 2" "--board_friction_scale 4"
            "--board_height_offset 0.02" "--board_height_offset 0.04" "--board_height_offset 0.06"
            "--num_markers 4" "--num_markers 12" "--num_markers 16"
        ) ;;
    *) echo "Unknown task: $TASK (push or wipe)" >&2; exit 1 ;;
esac

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
source "$VENV_DIR/bin/activate"
export MUJOCO_GL=osmesa OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

mkdir -p "$RUN_DIR/eval_q3"
echo "commit=$(git rev-parse HEAD) slurm_job_id=${SLURM_JOB_ID:-unknown}" >> "$RUN_DIR/eval_q3/provenance.txt"
for setting in "${SETTINGS[@]}"; do
    read -r flag value <<< "$setting"
    out="$RUN_DIR/eval_q3/${TASK}_${flag#--}${value}.csv"
    [ -f "$out" ] && continue
    python -u tools/morphbench_eval.py \
        --run_dir "$RUN_DIR" \
        --tasks "$TASK_NAME" \
        --episodes "${MANIMORPH_EVAL_EPISODES:-50}" \
        --num_envs "${MANIMORPH_EVAL_ENVS:-8}" \
        "$flag" "$value" \
        --out "$out.partial"
    mv "$out.partial" "$out"
done
