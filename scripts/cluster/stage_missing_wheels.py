#!/usr/bin/env python3
"""Stage pure-Python wheels unavailable in the Alliance wheelhouse."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen


PACKAGES = (
    ("pynput", "1.8.1"),
    ("python-xlib", "0.33"),
    ("robosuite", "1.4.1"),
    ("pyrr", "0.10.3"),  # requirements-morphbench.txt
)


def parse_args():
    parser = argparse.ArgumentParser()
    default = Path(os.environ.get("SCRATCH", "")) / "wheelhouse"
    parser.add_argument("--wheelhouse", type=Path, default=default)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release_wheel(package, version):
    url = f"https://pypi.org/pypi/{package}/{version}/json"
    with urlopen(url, timeout=60) as response:
        metadata = json.load(response)
    matches = [
        item
        for item in metadata["urls"]
        if item["packagetype"] == "bdist_wheel"
        and item["filename"].endswith("none-any.whl")
    ]
    if len(matches) != 1:
        names = [item["filename"] for item in matches]
        raise RuntimeError(f"Expected one universal wheel for {package}=={version}: {names}")
    return matches[0]


def download(item, destination):
    expected = item["digests"]["sha256"]
    if destination.is_file() and sha256(destination) == expected:
        print(f"Verified cached wheel: {destination.name}")
        return

    partial = destination.with_suffix(destination.suffix + ".part")
    partial.unlink(missing_ok=True)
    print(f"Downloading {destination.name}")
    digest = hashlib.sha256()
    with urlopen(item["url"], timeout=120) as source, partial.open("wb") as output:
        total = int(source.headers.get("Content-Length", 0))
        written = 0
        last_percent = -1
        while chunk := source.read(1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
            written += len(chunk)
            percent = int(written * 100 / total) if total else 0
            if percent >= last_percent + 5 or written == total:
                if total:
                    print(f"  {percent:3d}% ({written / 2**20:.1f}/{total / 2**20:.1f} MiB)")
                else:
                    print(f"  {written / 2**20:.1f} MiB")
                last_percent = percent
    if digest.hexdigest() != expected:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {destination.name}")
    partial.replace(destination)
    print(f"SHA256 verified: {destination.name}")


def main():
    args = parse_args()
    if not str(args.wheelhouse):
        raise RuntimeError("Set SCRATCH or pass --wheelhouse")
    args.wheelhouse.mkdir(parents=True, exist_ok=True)
    for package, version in PACKAGES:
        item = release_wheel(package, version)
        download(item, args.wheelhouse / item["filename"])


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Wheel staging failed: {error}", file=sys.stderr)
        raise
