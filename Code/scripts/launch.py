#!/usr/bin/env python3
"""Shell-entry support: resolve local paths, then run the unchanged trainer or inference."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

from setup import installation


MODEL_SETTINGS = {
    "Fun-Audio-Chat": {"name": "fun", "steps": 250},
    "StepAudio2-mini": {"name": "step", "steps": 150},
}
RELEASE = Path(__file__).resolve().parents[2]


def configuration_builder(model_dir):
    path = model_dir / "prepare-config.py"
    spec = importlib.util.spec_from_file_location("waverl_prepare_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


def training_config(model_dir, paths_file, output):
    if not paths_file.is_file():
        raise FileNotFoundError(
            f"Create {paths_file} from GRPO/configs/paths.example.json and set your local paths."
        )
    paths = json.loads(paths_file.read_text())
    runtime = installation(model_dir)
    paths.update(
        student_packages=runtime["student_packages"],
        text_judge_packages=runtime["text_judge_packages"],
        runtime_paths={
            "driver": [],
            "student": [],
            "reward": [runtime["reward_packages"]],
            "text_judge": [],
            "common": runtime["shared_packages"],
        },
    )
    config = configuration_builder(model_dir)(paths, output)
    required = ["student_model", "teacher_model", "asr_model", "data", "dnsmos_model",
                "tts_source", "asr_source", "vad_source"]
    required += ["vocoder_model", "speaker_embedding"] if model_dir.name == "Fun-Audio-Chat" else ["speaker_wav"]
    missing = [f"{key}: {config[key]}" for key in required if not Path(config[key]).exists()]
    if not Path(config["text_reward"]["model"]).is_dir():
        missing.append(f"text_judge_model: {config['text_reward']['model']}")
    if missing:
        raise FileNotFoundError("Missing local resources:\n" + "\n".join(missing))
    return config


def train(model_dir, argv):
    defaults = MODEL_SETTINGS[model_dir.name]
    parser = argparse.ArgumentParser(prog="bash train.sh", description="Start WaveRL training.")
    parser.add_argument("--paths", type=Path, default=Path(os.environ.get("PATHS_FILE", model_dir / "paths.local.json")))
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("OUTPUT_DIR", RELEASE / "outputs" / f"waverl-{defaults['name']}")))
    parser.add_argument("--steps", type=int, help=f"Optimizer updates (default: {defaults['steps']})")
    parser.add_argument("--resume", type=Path, help="Full training-state checkpoint directory")
    parser.add_argument("--dry-run", action="store_true", help="Check paths and print the resolved configuration without training")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.steps is None:
        args.steps = 2 if args.smoke else defaults["steps"]
    if args.steps < 1:
        parser.error("--steps must be positive")
    output = args.output_dir.expanduser().resolve()
    config = training_config(model_dir, args.paths.expanduser().resolve(), output)
    if args.resume:
        resume = args.resume.expanduser().resolve()
        if not (resume / "metadata.json").is_file():
            raise FileNotFoundError(f"Not a full training-state checkpoint: {resume}")
    else:
        for relative in ("config/resolved_config.json", "resolved_config.json"):
            if (output / relative).exists():
                raise FileExistsError(f"Run already exists: {output}. Use --resume or a new --output-dir.")

    if args.dry_run:
        print(json.dumps({"steps": args.steps, "resume": str(args.resume) if args.resume else None,
                          "config": config}, indent=2))
        return

    # Each launch gets its own config; existing run metadata is never overwritten.
    launches = output / "launch"
    launches.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-")
    with tempfile.NamedTemporaryFile(mode="w", dir=launches, prefix=prefix, suffix=".json", delete=False) as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
        config_path = stream.name
    command = [sys.executable, str(model_dir / "waverl-train.py"), "--config", config_path,
               "--output-dir", str(output), "--steps", str(args.steps)]
    for flag, value in (("--resume", resume if args.resume else None), ("--workers", args.workers),
                        ("--grad-accum", args.grad_accum), ("--run-name", args.run_name)):
        if value is not None:
            command += [flag, str(value)]
    if args.smoke:
        command.append("--smoke")
    os.execv(sys.executable, command)


def infer(model_dir, argv):
    # Inference uses the active environment installed by setup.sh.
    command = [sys.executable, str(model_dir / "waverl-infer.py"), *argv]
    os.execv(sys.executable, command)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("action", choices=("train", "infer"))
    args, remaining = parser.parse_known_args()
    model_dir = args.model_dir.resolve()
    if model_dir.name not in MODEL_SETTINGS:
        parser.error("Unknown model directory")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if args.action == "train":
        train(model_dir, remaining)
    else:
        infer(model_dir, remaining)


if __name__ == "__main__":
    main()
