#!/bin/bash
#SBATCH --account=def-gberseth
#SBATCH --job-name=mb-q3-eval
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Evaluate one finished push-trained run on push with the box size, density and
# friction scaled one at a time; writes <run_dir>/eval_q3/<setting>.csv and skips
# settings already done. Resources come from the sbatch command line:
#   sbatch --cpus-per-task 8 --mem 8G --time 3:00:00 --gres gpu:... \
#       --export ALL,MORPHBENCH_ROOT=... scripts/cluster/submit_morphbench_q3_eval.sh <run_dir>

set -eEuo pipefail
export PYTHONDONTWRITEBYTECODE=1

RUN_DIR=${1:?Usage: submit_morphbench_q3_eval.sh <run_dir>}
[ -f "$RUN_DIR/COMPLETED" ] || { echo "Run has not completed: $RUN_DIR" >&2; exit 1; }
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
: "${MORPHBENCH_ROOT:?MORPHBENCH_ROOT must point at the pinned MorphBench checkout}"
VENV_DIR="${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-morphbench-py311}"

# "size density friction" scales; 1 1 1 re-runs the nominal box under the same evaluator.
SETTINGS=(
    "0.5 1 1" "0.75 1 1" "1 1 1" "1.25 1 1" "1.5 1 1"
    "1 0.5 1" "1 2 1" "1 4 1"
    "1 1 0.5" "1 1 2" "1 1 4"
)

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
source "$VENV_DIR/bin/activate"
export MUJOCO_GL=osmesa OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

mkdir -p "$RUN_DIR/eval_q3"
echo "commit=$(git rev-parse HEAD) slurm_job_id=${SLURM_JOB_ID:-unknown}" >> "$RUN_DIR/eval_q3/provenance.txt"
for setting in "${SETTINGS[@]}"; do
    read -r size density friction <<< "$setting"
    out="$RUN_DIR/eval_q3/box${size}_density${density}_friction${friction}.csv"
    [ -f "$out" ] && continue
    python -u tools/morphbench_eval.py \
        --run_dir "$RUN_DIR" \
        --tasks MorphBenchPush \
        --episodes "${MANIMORPH_EVAL_EPISODES:-50}" \
        --num_envs "${MANIMORPH_EVAL_ENVS:-8}" \
        --box_scale "$size" --box_density_scale "$density" --box_friction_scale "$friction" \
        --out "$out.partial"
    mv "$out.partial" "$out"
done
