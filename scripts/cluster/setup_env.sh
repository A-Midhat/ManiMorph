#!/bin/bash

# Create the persistent Python environment shared by ManiMorph Slurm jobs.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0

: "${SCRATCH:?SCRATCH must be set by the cluster environment}"
VENV_DIR="${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-icra27-py311}"
WHEELHOUSE="${MANIMORPH_WHEELHOUSE:-$SCRATCH/wheelhouse}"

if [ -e "$VENV_DIR" ]; then
    echo "Environment already exists: $VENV_DIR" >&2
    echo "Remove or rename it explicitly before rebuilding." >&2
    exit 1
fi

mkdir -p "$(dirname "$VENV_DIR")" "$WHEELHOUSE"
virtualenv --no-download "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install \
    --no-index \
    --find-links "$WHEELHOUSE" \
    -r requirements-cluster.txt
python -m pip install --no-deps -e .

python - <<'PY'
from importlib.metadata import version

from packaging.version import Version

import gym
import lxml
import mujoco
import numpy
import robosuite
import scipy
import tensorboard
import torch
import wandb

wandb_version = version("wandb")
mujoco_version = version("mujoco")
assert Version(wandb_version).base_version == "0.27.2", wandb_version
assert Version(mujoco_version).base_version == "3.3.0", mujoco_version
print(
    f"Python environment ready: torch={torch.__version__}, "
    f"mujoco={mujoco.__version__}, wandb={wandb.__version__}"
)
PY

python -m pip freeze > "$VENV_DIR/requirements.freeze.txt"
touch "$VENV_DIR/.manimorph-ready"

echo "Environment ready: $VENV_DIR"
echo "Next, authenticate once with:"
echo "  source $VENV_DIR/bin/activate"
echo "  wandb login --relogin --verify"
