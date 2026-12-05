"""Opt-in sparse multi-image DA3 -> shared scene/replay -> RGB proxy chain.

This composes the checked single-image chain stages without claiming V2V.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from . import da3_single_chain as shared
except ImportError:
    import da3_single_chain as shared

SCHEMA = shared.MULTI_SCHEMA
MIN_FRAMES = shared.MIN_MULTI_FRAMES
MAX_FRAMES = shared.MAX_MULTI_FRAMES


def run(rgb_dir: Path, actions_path: Path, weights: Path, output: Path,
        device: str, *, observation_provider=None, scene_builder_provider=None) -> dict:
    return shared.run(rgb_dir, actions_path, weights, output, device,
                      observation_provider=observation_provider, multi_image=True,
                      scene_builder_provider=scene_builder_provider)


def check(output: Path) -> dict:
    return shared.check(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("rgb_observation_dir", type=Path)
    run_parser.add_argument("actions_json", type=Path)
    run_parser.add_argument("weights_dir", type=Path)
    run_parser.add_argument("output_dir", type=Path)
    run_parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    check_parser = sub.add_parser("check")
    check_parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        result = run(args.rgb_observation_dir, args.actions_json, args.weights_dir,
                     args.output_dir, args.device)
        print(json.dumps(result, sort_keys=True))
        if result["status"] != "complete":
            parser.exit(2, "DA3 sparse multi-image chain failed; see chain.json\n")
    else:
        result = check(args.output_dir)
        print(json.dumps(result, sort_keys=True))
        if not result["passed"]:
            parser.exit(2, "DA3 sparse multi-image chain check failed\n")


if __name__ == "__main__":
    main()
