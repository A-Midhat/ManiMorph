#!/usr/bin/env python3
"""Apply and record the verified Robosuite 1.4.1 Sawyer mesh patch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metamorph.evaluation.sawyer_asset import patch_sawyer_asset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-path", type=Path)
    parser.add_argument("--provenance", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = patch_sawyer_asset(args.asset_path)
    if args.provenance is not None:
        args.provenance.parent.mkdir(parents=True, exist_ok=True)
        args.provenance.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
