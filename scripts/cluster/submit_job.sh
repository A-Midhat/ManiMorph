#!/bin/bash
#SBATCH --account=def-gberseth
#SBATCH --time=4-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --job-name=manimorph
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=alimidhat61@gmail.com
#SBATCH --mail-type=END,FAIL

# Usage: sbatch --job-name=METHOD_sSEED submit_job.sh CONFIG_FILE SEED

CONFIG_FILE=$1
SEED=$2

if [ -z "$CONFIG_FILE" ] || [ -z "$SEED" ]; then
    echo "Usage: sbatch submit_job.sh <config.yaml> <seed>"
    exit 1
fi

METHOD=$(basename "$CONFIG_FILE" .yaml | tr '[:lower:]' '[:upper:]')

echo "Method: $METHOD | Config: $CONFIG_FILE | Seed: $SEED"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start: $(date)"

module load StdEnv/2023 python/3.11 mujoco

virtualenv --no-download $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate

pip install --no-index torch torchvision
pip install --no-index numpy scipy
pip install -e . --no-deps 2>/dev/null || true
# pip install robosuite mujoco  # uncomment if needed

OUT_DIR="./output/CLUSTER_${METHOD}_s${SEED}"
mkdir -p "$OUT_DIR" logs

python tools/train_ppo.py \
    --cfg "$CONFIG_FILE" \
    RNG_SEED="$SEED" \
    OUT_DIR="$OUT_DIR" \
    DEVICE="cuda:0" \
    LOGGING.USE_WANDB=True \
    LOGGING.PROJECT="MR-MT_CLUSTER" \
    LOGGING.ENTITY="alimidhat62-org"

echo "Done: $(date) | Output: $OUT_DIR"
