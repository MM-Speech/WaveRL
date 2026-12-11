#!/usr/bin/env python3
"""Run WaveRL on local GPUs, or attach to Ray using RAY_ADDRESS."""

import argparse
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def prepare_runtime(config):
    """Configure driver imports and put writable caches in the run directory."""
    runtime_paths = config.get("runtime_paths", {})
    paths = (
        [str(HERE / "GRPO/src")]
        + runtime_paths.get("driver", [])
        + runtime_paths.get("common", [])
    )
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    sys.path[:0] = paths

    # Ray uses UNIX sockets, whose paths are limited to 107 bytes on Linux.
    # Keep process scratch local and short, independently of checkpoint paths.
    os.environ.setdefault("RAY_TMPDIR", f"/tmp/waverl-{os.getuid()}")

    root = Path(config["runtime_root"]) / "driver"
    caches = {
        "HF_HOME": "hf",
        "HF_MODULES_CACHE": "hf/modules",
        "TORCH_HOME": "torch",
        "XDG_CACHE_HOME": "xdg",
        "MPLCONFIGDIR": "matplotlib",
        "NUMBA_CACHE_DIR": "numba",
        "TMPDIR": "tmp",
    }
    for variable, directory in caches.items():
        path = root / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)

    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1",
        RAY_USAGE_STATS_ENABLED="0",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )


def main():
    # Help does not import PyTorch, Ray or any model weights.
    if "--help" in sys.argv or "-h" in sys.argv:
        print("Usage: python waverl-train.py --config CONFIG [options]")
        print("  --steps N             Stop after N optimizer updates")
        print("  --resume DIRECTORY    Resume a full training-state checkpoint")
        print("  --run-name NAME       Set the run name")
        print("  --output-dir PATH     Override the output directory")
        print("  --workers N           Override student worker count")
        print("  --grad-accum N        Override gradient accumulation")
        print("  --smoke               Use the reduced diagnostic profile")
        print("Prepare paths with prepare-config.py. See README.md or README.zh-CN.md.")
        return

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", required=True)
    args, _ = parser.parse_known_args()
    config = json.loads(Path(args.config).read_text())
    prepare_runtime(config)

    from step_grpo.training.train import main as train

    train()


if __name__ == "__main__":
    main()
