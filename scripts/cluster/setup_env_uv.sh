#!/bin/bash

# Create the ManiMorph Python environment from uv.lock.
#
# Alternative to setup_env.sh, which resolves against the Alliance wheelhouse
# with pip. This path installs the exact, hash-pinned set recorded in uv.lock,
# so every cluster and every rebuild gets byte-identical dependencies.
#
# Run on a LOGIN node: compute nodes have no outbound network, and one package
# in the graph has to be compiled (see the CPATH shim below). Jobs then reuse
# the resulting venv read-only.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"

module load StdEnv/2023 python/3.11 gcc opencv

: "${SCRATCH:?SCRATCH must be set by the cluster environment}"
VENV_DIR="${MANIMORPH_VENV:-$SCRATCH/venvs/manimorph-icra27-py311-uv}"

# Keep uv's cache on shared storage: $HOME is small, and a warm cache is what
# lets a rebuild run without re-downloading ~2 GB of torch wheels.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SCRATCH/uv-cache}"
export UV_PROJECT_ENVIRONMENT="$VENV_DIR"
export UV_PYTHON_PREFERENCE=only-system

if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found. Install it once with:" >&2
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

# --- The CPATH shim -------------------------------------------------------
# `uv sync` compiles evdev from source. It is sdist-only on PyPI at every
# version, and it is a hard dependency of the pinned stack:
#     robosuite 1.4.1 -> pynput 1.8.1 -> evdev (linux only)
# The build fails against CVMFS's gcc, which reads the gentoo-2023 copy of
# linux/input-event-codes.h and is missing macros the current evdev sources
# reference (KEY_REFRESH_RATE_TOGGLE, KEY_CAMERA_ACCESS_*, KEY_ACCESSIBILITY,
# KEY_DO_NOT_DISTURB). The host's /usr/include copy has them.
#
# setup_env.sh never hits this because it installs `--no-index --find-links`
# from the Alliance wheelhouse, which ships a prebuilt evdev wheel. Resolving
# from PyPI, as a portable lockfile must, means building it.
#
# Symlink ONLY linux/, never all of /usr/include: putting the host's glibc
# headers ahead of CVMFS's would mix ABIs against the libc these wheels target.
# CPATH is prepended, not assigned -- the module system already populates it.
MANIMORPH_INCLUDE_SHIM="${MANIMORPH_INCLUDE_SHIM:-$HOME/.local/include-shim}"
if [ ! -L "$MANIMORPH_INCLUDE_SHIM/linux" ]; then
    mkdir -p "$MANIMORPH_INCLUDE_SHIM"
    ln -sfn /usr/include/linux "$MANIMORPH_INCLUDE_SHIM/linux"
fi
case ":${CPATH:-}:" in
    *":$MANIMORPH_INCLUDE_SHIM:"*) ;;   # sourcing twice must not duplicate
    *) export CPATH="$MANIMORPH_INCLUDE_SHIM${CPATH:+:$CPATH}" ;;
esac

if [ -f "$VENV_DIR/.manimorph-ready" ]; then
    echo "Environment already verified: $VENV_DIR"
    exit 0
fi

mkdir -p "$(dirname "$VENV_DIR")"

# --frozen: install exactly uv.lock, never re-resolve. A drifting lockfile is
# the one thing that would make two jobs in the same campaign differ.
uv sync --frozen --no-editable
uv pip install --no-deps -e .

"$VENV_DIR/bin/python" - <<'PY'
from importlib.metadata import version

from packaging.version import Version

# Mirrors the assertion block in setup_env.sh so the two install paths are held
# to the same stack. MuJoCo comes from the lock here rather than the module.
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
    "torch": "2.2.0",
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

"$VENV_DIR/bin/python" -c "import metamorph, robosuite, mujoco, torch; print('imports OK')"

uv pip freeze > "$VENV_DIR/requirements.freeze.txt"
touch "$VENV_DIR/.manimorph-ready"

echo "Environment ready: $VENV_DIR"
echo "Jobs should activate it with:"
echo "  source $VENV_DIR/bin/activate"
echo "Next, authenticate once with:"
echo "  wandb login --relogin --verify"
