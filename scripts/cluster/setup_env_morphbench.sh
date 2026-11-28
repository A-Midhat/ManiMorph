#!/bin/bash

# Build the ManiMorph cluster environment plus the MorphBench task dependencies
# in a separate venv, leaving the robosuite-only environment untouched.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"

: "${SCRATCH:?SCRATCH must be set by the cluster environment}"
export MANIMORPH_VENV="${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-morphbench-py311}"
WHEELHOUSE="${MANIMORPH_WHEELHOUSE:-$SCRATCH/wheelhouse}"

if [ -f "$MANIMORPH_VENV/.morphbench-ready" ]; then
    echo "Environment already verified: $MANIMORPH_VENV"
    exit 0
fi

bash scripts/cluster/setup_env.sh

module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0
source "$MANIMORPH_VENV/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements-morphbench.txt
# H100 nodes need sm_90 kernels; 2.3.0 is the lowest wheelhouse torch that has them.
case "${CC_CLUSTER:-}" in
    rorqual|fir|nibi) TORCH_VERSION=2.3.0 ;;
    *) TORCH_VERSION=2.2.0 ;;
esac
# --no-deps: the metamorph package pins torch 2.2.0, which is the point of the swap.
python -m pip install --no-index --no-deps --find-links "$WHEELHOUSE" "torch==$TORCH_VERSION"
export TORCH_VERSION
# The only accepted conflict is metamorph's torch pin, which the H100 swap overrides.
CONFLICTS=$(python -m pip check | grep -v "^metamorph .* has requirement torch==" || true)
if [ -n "$CONFLICTS" ] && [ "$CONFLICTS" != "No broken requirements found." ]; then
    echo "$CONFLICTS" >&2
    exit 1
fi

python - <<'PY'
import os
from importlib.metadata import version

from packaging.version import Version

for line in open("requirements-morphbench.txt"):
    line = line.split("#")[0].strip()
    if line:
        name, expected = line.split("==")
        assert Version(version(name)).base_version == expected, (name, version(name), expected)
assert Version(version("torch")).base_version == os.environ["TORCH_VERSION"], version("torch")
print("MorphBench package versions verified")
PY

python -m pip freeze > "$MANIMORPH_VENV/requirements.freeze.txt"
touch "$MANIMORPH_VENV/.morphbench-ready"
echo "Environment ready: $MANIMORPH_VENV"
