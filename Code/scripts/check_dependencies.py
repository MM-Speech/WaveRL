#!/usr/bin/env python3
"""Validate dependency metadata and native imports without loading model weights."""

import argparse
from collections import deque
import importlib
import importlib.machinery
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


RELEASE = Path(__file__).resolve().parents[2]


def requirement_lines(path):
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            yield from requirement_lines((path.parent / line[3:].strip()).resolve())
        else:
            yield Requirement(line)


def check_requirements(paths):
    """Check the active dependency closure, excluding unrelated host packages."""
    pending = deque(req for path in paths for req in requirement_lines(path)
                    if req.marker is None or req.marker.evaluate({"extra": ""}))
    visited = set()
    failures = set()
    versions = {}
    while pending:
        req = pending.popleft()
        name = canonicalize_name(req.name)
        try:
            distribution = importlib.metadata.distribution(req.name)
        except importlib.metadata.PackageNotFoundError:
            failures.add(f"Missing dependency: {req}")
            continue
        versions[name] = distribution.version
        if req.specifier and not req.specifier.contains(distribution.version, prereleases=True):
            failures.add(f"{req.name}=={distribution.version} does not satisfy {req}")
        key = (name, tuple(sorted(req.extras)))
        if key in visited:
            continue
        visited.add(key)
        for dependency in distribution.requires or []:
            child = Requirement(dependency)
            if child.marker is None or any(
                child.marker.evaluate({"extra": extra}) for extra in {"", *req.extras}
            ):
                pending.append(child)
    if failures:
        raise RuntimeError("Dependency conflicts:\n" + "\n".join(sorted(failures)))
    return versions


def check_imports(model_dir, role):
    package = "fac_grpo" if model_dir.name == "Fun-Audio-Chat" else "step_grpo"
    sys.path[:0] = [str(model_dir / "GRPO/src"), str(model_dir / "native_model")]
    modules = ["torch", "torchaudio", "transformers", "accelerate", "numpy", "ray"]
    if role == "student":
        modules += [f"{package}.training.train", "librosa", "soundfile", "onnxruntime"]
        if package == "fac_grpo":
            modules += ["funaudiochat.modeling_funaudiochat", "utils.cosyvoice_detokenizer",
                        "cosyvoice.flow.DiT.dit", "matcha.models.components.flow_matching",
                        "cosyvoice.dataset.processor", "cosyvoice.hifigan.hifigan"]
        else:
            modules += ["stepaudio2", "token2wav", "cosyvoice2.flow.flow",
                        "cosyvoice2.flow.decoder_dit"]
    elif role == "reward":
        sys.path[:0] = [str(RELEASE / "third_party/Qwen3-TTS"),
                        str(RELEASE / "third_party/Qwen3-ASR"),
                        str(RELEASE / "third_party/silero-vad/src")]
        # Match the training ASR adapter: its timestamp-free path imports only
        # the Transformers backend, not the unused optional forced aligner.
        asr_path = RELEASE / "third_party/Qwen3-ASR/qwen_asr"
        namespace = types.ModuleType("qwen_asr")
        namespace.__path__ = [str(asr_path)]
        namespace.__spec__ = importlib.machinery.ModuleSpec("qwen_asr", loader=None, is_package=True)
        namespace.__spec__.submodule_search_locations = namespace.__path__
        sys.modules["qwen_asr"] = namespace
        modules += ["qwen_tts", "qwen_asr.core.transformers_backend", "silero_vad",
                    "librosa", "soundfile", "onnxruntime", "whisper.normalizers.english"]
    else:
        modules += [f"{package}.rewards.text_judge"]

    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:
            raise RuntimeError(f"Cannot import {name}: {exc}") from exc

    if role == "student":
        from hyperpyyaml import load_hyperpyyaml
        # Import success alone does not catch incompatible YAML loader versions.
        parsed = load_hyperpyyaml("probe: [text, speech]\n")
        if parsed != {"probe": ["text", "speech"]}:
            raise RuntimeError("Native decoder YAML parsing check failed")

    # Exercise the native audio libraries on CPU; no model is instantiated.
    if role != "text-judge":
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
        samples = torch.zeros(1, 1600)
        resampled = torchaudio.functional.resample(samples, 16000, 24000)
        if tuple(resampled.shape) != (1, 2400):
            raise RuntimeError("Audio resampling check failed")
        with tempfile.TemporaryDirectory(prefix="audio-check-") as directory:
            path = Path(directory) / "probe.wav"
            sf.write(path, np.zeros(1600, dtype=np.float32), 16000)
            audio, rate = sf.read(path)
            if rate != 16000 or len(audio) != 1600:
                raise RuntimeError("Audio read/write check failed")
    return modules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--role", required=True, choices=("student", "reward", "text-judge"))
    parser.add_argument("--cache-dir", required=True, type=Path)
    args = parser.parse_args()
    cache = args.cache_dir.resolve()
    for variable, name in (("HF_HOME", "hf"), ("HF_MODULES_CACHE", "hf/modules"),
                           ("MPLCONFIGDIR", "matplotlib"), ("NUMBA_CACHE_DIR", "numba"),
                           ("XDG_CACHE_HOME", "xdg"), ("TORCH_HOME", "torch"), ("TMPDIR", "tmp")):
        directory = cache / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(directory)
    tempfile.tempdir = str(cache / "tmp")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model_dir = args.model_dir.resolve()
    requirements = model_dir / "GRPO/requirements"
    paths = {
        "student": [model_dir / "requirements.txt"],
        "reward": [requirements / "reward.txt"],
        "text-judge": [requirements / "text-judge.txt"],
    }[args.role]
    versions = check_requirements(paths)
    missing_tools = [name for name in ("ffmpeg", "sox") if shutil.which(name) is None]
    if missing_tools:
        raise RuntimeError("Missing system audio tools: " + ", ".join(missing_tools))
    modules = check_imports(model_dir, args.role)
    report = {"role": args.role, "packages_checked": len(versions), "imports_checked": modules,
              "versions": versions, "model_weights_loaded": False,
              "native_yaml_checked": args.role == "student"}
    (cache / "dependencies.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{args.role}: {len(versions)} packages and {len(modules)} imports passed.")


if __name__ == "__main__":
    main()
