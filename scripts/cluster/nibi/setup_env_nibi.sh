#!/bin/bash

# Create the ManiMorph Python environment for NIBI.
#
# Same wheelhouse-based recipe as scripts/cluster/setup_env.sh, differing only
# in the requirements file and the expected torch version: Nibi's H100s need
# sm_90 kernels, which the pinned torch 2.2.0 does not have. See the header of
# requirements-nibi.txt for the full reasoning.
#
# Run on a LOGIN node.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$REPO_ROOT"

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0

: "${SCRATCH:?SCRATCH must be set by the cluster environment}"
VENV_DIR="${MANIMORPH_VENV:-$HOME/venvs/manimorph-rodri-py311}"
WHEELHOUSE="${MANIMORPH_WHEELHOUSE:-$SCRATCH/wheelhouse}"

mkdir -p "$(dirname "$VENV_DIR")" "$WHEELHOUSE"
if [ -f "$VENV_DIR/.manimorph-ready" ]; then
    echo "Environment already verified: $VENV_DIR"
    exit 0
fi
python scripts/cluster/stage_missing_wheels.py --wheelhouse "$WHEELHOUSE"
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
    -r requirements-nibi.txt
# --no-build-isolation: pyproject.toml declares a setuptools build backend, so
# without this pip would spin up an isolated build env and fetch setuptools from
# PyPI -- which defeats the --no-index install above and fails on any node
# without outbound network. setuptools is already present in the virtualenv.
python -m pip install --no-deps --no-build-isolation -e .
# `pip check` will flag exactly one conflict here, and it is expected:
# pyproject.toml pins torch==2.2.0 for the Narval path, while this env
# deliberately installs 2.3.0 for sm_90. Tolerate that single line and
# nothing else -- a real dependency break must still fail the setup.
PIP_CHECK_OUTPUT=$(python -m pip check || true)
UNEXPECTED=$(printf '%s\n' "$PIP_CHECK_OUTPUT" \
    | grep -v '^No broken requirements found\.$' \
    | grep -v '^$' \
    | grep -vE '^metamorph .* has requirement torch==2\.2\.0, but you have torch 2\.3\.0' || true)
if [ -n "$UNEXPECTED" ]; then
    echo 'Unexpected dependency conflicts:' >&2
    printf '%s\n' "$UNEXPECTED" >&2
    exit 1
fi
echo 'pip check: only the expected metamorph/torch pin conflict (see requirements-nibi.txt)'

python - <<'PY'
from importlib.metadata import version

from packaging.version import Version

expected = {
    "gym": "0.17.1",
    "lxml": "5.3.1",
    "mujoco": "3.3.0",
    "numpy": "1.26.4",
    "pynput": "1.8.1",
    "PyYAML": "6.0.2",
    "python-xlib": "0.33",
    "robosuite": "1.4.1",
    "scipy": "1.15.2",
    "tensorboard": "2.19.0",
    "torch": "2.3.0",
    "wandb": "0.27.2",
}
installed = {name: version(name) for name in expected}
for name, expected_version in expected.items():
    assert Version(installed[name]).base_version == expected_version, (
        name,
        installed[name],
        expected_version,
    )
print("Cluster package versions verified:")
for name in sorted(installed):
    print(f"  {name}={installed[name]}")
PY

# The reason this Nibi-specific setup exists: assert the build can target
# H100. get_arch_flags reads the compiled binary, so it works on a login
# node with no GPU attached.
python - <<'ARCHCHECK'
import torch

flags = torch._C._cuda_getArchFlags() or ''
archs = flags.split()
print(f'torch {torch.__version__} CUDA arch flags: {flags}')
if 'sm_90' not in archs:
    raise SystemExit(
        f"This torch cannot run on Nibi's H100s: sm_90 missing from {archs}"
    )
print('sm_90 present: this build can execute on Nibi H100 GPUs')
ARCHCHECK

python -m pip freeze > "$VENV_DIR/requirements.freeze.txt"
touch "$VENV_DIR/.manimorph-ready"

echo "Environment ready: $VENV_DIR"
echo "Next, authenticate once with:"
echo "  source $VENV_DIR/bin/activate"
echo "  wandb login --relogin --verify"
