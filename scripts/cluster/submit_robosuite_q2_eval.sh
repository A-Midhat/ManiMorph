#!/bin/bash
#SBATCH --job-name=rq2-eval
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Deterministic per-pair evaluation of one robosuite Q2 run; writes <run_dir>/eval.csv.
# Usage: sbatch --account A --cpus-per-task N --mem M --time T scripts/cluster/submit_robosuite_q2_eval.sh <run_dir> [eval args]

set -eEuo pipefail
RUN_DIR=${1:?Usage: submit_robosuite_q2_eval.sh <run_dir> [eval args]}
shift
REPO_ROOT=${MANIMORPH_REPO_ROOT:-$SLURM_SUBMIT_DIR}
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
source "${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-icra27-py311}/bin/activate"

echo "commit=$(git rev-parse HEAD) run_dir=$RUN_DIR"
python -u tools/robosuite_q2_eval.py --run_dir "$RUN_DIR" "$@"
