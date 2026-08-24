"""Verified compatibility patch for the Robosuite 1.4.1 Sawyer visual meshes."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any


ROBOSUITE_VERSION = "1.4.1"
ORIGINAL_SHA256 = "a0a9743d868c23e157e57b3415c582c2223379aefaebf54c5dbff3653998fbaf"
PATCHED_SHA256 = "8e2be7b5ae05b9ea027afce3986bb378390a843d79865d33a5c8aac13adfa208"
PATCHES = (
    (
        b'<mesh name="head_1" file="obj_meshes/head/head_1.obj"/>',
        b'<mesh name="head_1" file="obj_meshes/head/head_1.obj" inertia="shell"/>',
    ),
    (
        b'<mesh name="head_4" file="obj_meshes/head/head_4.obj"/>',
        b'<mesh name="head_4" file="obj_meshes/head/head_4.obj" inertia="shell"/>',
    ),
)


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def locate_sawyer_xml() -> Path:
    spec = importlib.util.find_spec("robosuite")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Robosuite package could not be located")
    package_root = Path(next(iter(spec.submodule_search_locations)))
    path = package_root / "models/assets/robots/sawyer/robot.xml"
    if not path.is_file():
        raise FileNotFoundError(f"Sawyer asset not found: {path}")
    return path


def inspect_sawyer_asset(path: str | Path | None = None) -> dict[str, Any]:
    asset_path = Path(path) if path is not None else locate_sawyer_xml()
    content = asset_path.read_bytes()
    digest = sha256_bytes(content)
    original_counts = [content.count(original) for original, _ in PATCHES]
    patched_counts = [content.count(patched) for _, patched in PATCHES]
    if (
        digest == ORIGINAL_SHA256
        and original_counts == [1, 1]
        and patched_counts == [0, 0]
    ):
        state = "original"
    elif (
        digest == PATCHED_SHA256
        and original_counts == [0, 0]
        and patched_counts == [1, 1]
    ):
        state = "patched"
    else:
        state = "unknown"
    return {
        "path": str(asset_path.resolve()),
        "sha256": digest,
        "state": state,
        "original_marker_counts": original_counts,
        "patched_marker_counts": patched_counts,
    }


def require_patched_sawyer_asset(
    path: str | Path | None = None,
) -> dict[str, Any]:
    inspection = inspect_sawyer_asset(path)
    if inspection["state"] != "patched":
        raise RuntimeError(
            "Sawyer requires the verified Robosuite 1.4.1 shell-inertia patch; "
            "run tools/patch_sawyer_asset.py first. "
            f"Found state={inspection['state']} sha256={inspection['sha256']}"
        )
    return inspection


def patch_sawyer_asset(path: str | Path | None = None) -> dict[str, Any]:
    installed_version = importlib.metadata.version("robosuite")
    if installed_version.split("+", maxsplit=1)[0] != ROBOSUITE_VERSION:
        raise RuntimeError(
            f"Sawyer patch supports robosuite {ROBOSUITE_VERSION}, found {installed_version}"
        )

    asset_path = Path(path) if path is not None else locate_sawyer_xml()
    lock_path = asset_path.with_name(f".{asset_path.name}.manimorph.lock")
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        before = inspect_sawyer_asset(asset_path)
        if before["state"] == "patched":
            return {
                **before,
                "modified": False,
                "robosuite_version": installed_version,
            }
        if before["state"] != "original":
            raise RuntimeError(
                "Refusing to patch an unknown or partially modified Sawyer asset: "
                f"{json.dumps(before, sort_keys=True)}"
            )

        content = asset_path.read_bytes()
        for original, patched in PATCHES:
            if content.count(original) != 1 or content.count(patched) != 0:
                raise RuntimeError("Sawyer asset markers changed during validation")
            content = content.replace(original, patched, 1)
        if sha256_bytes(content) != PATCHED_SHA256:
            raise RuntimeError(
                "Patched Sawyer asset does not match the verified SHA-256"
            )

        mode = stat.S_IMODE(asset_path.stat().st_mode)
        with tempfile.NamedTemporaryFile(dir=asset_path.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            temporary_path.chmod(mode)
            os.replace(temporary_path, asset_path)
        finally:
            temporary_path.unlink(missing_ok=True)

        after = require_patched_sawyer_asset(asset_path)
        return {
            **after,
            "modified": True,
            "source_sha256": before["sha256"],
            "robosuite_version": installed_version,
        }
