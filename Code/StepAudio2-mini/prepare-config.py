#!/usr/bin/env python3
"""Resolve local paths while preserving the production training settings."""

import argparse
import hashlib
import json
from pathlib import Path


SOURCE_KEY = "student_source"
HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1]


def absolute_path(value):
    return str(Path(value).expanduser().resolve())


def build(paths, output):
    config = json.loads((HERE / "GRPO/configs/train.json").read_text())
    output = Path(output).expanduser().resolve()
    paths = dict(paths)

    for key in ("student_model", "teacher_model", "asr_model", "data", "student_packages"):
        config[key] = absolute_path(paths[key])

    # Only file locations and run metadata depend on the local machine.
    config.update(
        project=str(HERE / "GRPO"),
        workspace=str(output.parent),
        output_root=str(output.parent),
        output_directory=str(output),
        runtime_root=str(output / ".runtime"),
        tts_source=str(RELEASE / "third_party/Qwen3-TTS"),
        asr_source=str(RELEASE / "third_party/Qwen3-ASR"),
        vad_source=str(RELEASE / "third_party/silero-vad/src"),
        dnsmos_model=absolute_path(paths.get(
            "dnsmos_model",
            RELEASE / "third_party/DNS-Challenge/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
        )),
        runtime_paths={
            role: [absolute_path(path) for path in values]
            for role, values in paths.get("runtime_paths", {}).items()
        },
    )
    config[SOURCE_KEY] = str(HERE / "native_model")

    if SOURCE_KEY == "student_source":
        config["speaker_wav"] = absolute_path(paths.get(
            "speaker_wav", RELEASE / "assets/stepaudio2-mini/default_female.wav"
        ))
    else:
        config["vocoder_model"] = absolute_path(paths["vocoder_model"])
        config["speaker_embedding"] = absolute_path(paths.get(
            "speaker_embedding", RELEASE / "assets/fun-audio-chat/new_spk2info.pt"
        ))

    config["text_reward"]["model"] = absolute_path(paths["text_judge_model"])
    config["text_reward"]["packages"] = absolute_path(paths["text_judge_packages"])

    # Audio paths inside JSONL may be relocated. Pin the local manifest for
    # resume checks, while retaining the original manifest digest as provenance.
    config["source_dataset_sha256"] = config["dataset_sha256"]
    with Path(config["data"]).open("rb") as stream:
        config["dataset_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()

    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True, help="Local model/data paths JSON")
    parser.add_argument("--output-dir", required=True, help="New training run directory")
    parser.add_argument("--config-out", required=True, help="Resolved configuration to create")
    args = parser.parse_args()

    target = Path(args.config_out).expanduser()
    if target.exists():
        raise FileExistsError(target)

    paths = json.loads(Path(args.paths).expanduser().read_text())
    config = build(paths, args.output_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
