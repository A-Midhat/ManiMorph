#!/bin/bash

# Create the persistent Python environment shared by ManiMorph Slurm jobs.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0

: "${SCRATCH:?SCRATCH must be set by the cluster environment}"
VENV_DIR="${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-icra27-py311}"
WHEELHOUSE="${MANIMORPH_WHEELHOUSE:-$SCRATCH/wheelhouse}"

mkdir -p "$(dirname "$VENV_DIR")" "$WHEELHOUSE"
if [ -f "$VENV_DIR/.manimorph-ready" ]; then
    echo "Environment already verified: $VENV_DIR"
    exit 0
fi
if [ -e "$VENV_DIR" ]; then
    if [ ! -x "$VENV_DIR/bin/python" ]; then
        echo "Incomplete path is not a usable virtual environment: $VENV_DIR" >&2
        echo "Rename it explicitly before rebuilding." >&2
        exit 1
    fi
    echo "Resuming incomplete environment: $VENV_DIR"
else
    virtualenv --no-download "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

python -m pip install \
    --no-index \
    --find-links "$WHEELHOUSE" \
    -r requirements-cluster.txt
python -m pip install --no-deps -e .
python -m pip check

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
import wandb

wandb_version = version("wandb")
mujoco_version = version("mujoco")
torch_version = version("torch")
assert Version(wandb_version).base_version == "0.27.2", wandb_version
assert Version(mujoco_version).base_version == "3.3.0", mujoco_version
assert Version(torch_version).base_version == "2.2.0", torch_version
print(
    f"Python environment ready: torch={torch_version}, "
    f"mujoco={mujoco.__version__}, wandb={wandb.__version__}"
)
PY

python -m pip freeze > "$VENV_DIR/requirements.freeze.txt"
touch "$VENV_DIR/.manimorph-ready"

echo "Environment ready: $VENV_DIR"
echo "Next, authenticate once with:"
echo "  source $VENV_DIR/bin/activate"
echo "  wandb login --relogin --verify"
