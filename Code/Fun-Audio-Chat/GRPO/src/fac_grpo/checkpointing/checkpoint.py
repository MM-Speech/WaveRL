"""HF exports and a bounded set of atomically published training states."""

import json
import os
from pathlib import Path
import random
import re
import shutil

import numpy as np
import torch


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def export_huggingface(policy, path):
    """Full model, original processor, custom auto loader, and FP32 head shards."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    stage = path.with_name(path.name + ".partial")
    if stage.is_dir():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=False)
    policy.model.save_pretrained(stage, safe_serialization=True, max_shard_size="4GB")
    # Preserve the official processor assets exactly, including speech tokenizer.
    base = Path(policy.config["student_model"])
    for source in base.iterdir():
        if source.name == "speech_tokenizer":
            shutil.copytree(source, stage / source.name)
        elif source.is_file() and source.suffix in {".json", ".txt", ".jinja"}:
            if source.name not in {
                "config.json",
                "generation_config.json",
                "model.safetensors.index.json",
            }:
                shutil.copy2(source, stage / source.name)
    official = Path(policy.config["fac_source"]) / "funaudiochat"
    for name in [
        "configuration_funaudiochat.py",
        "modeling_funaudiochat.py",
        "processing_funaudiochat.py",
    ]:
        shutil.copy2(official / name, stage / name)
    for name in ["modeling_export.py", "hf_weights.py"]:
        shutil.copy2(Path(__file__).with_name(name), stage / name)
    config_path = stage / "config.json"
    cfg = json.loads(config_path.read_text())
    cfg.update(
        architectures=["FACSpeechHeadForConditionalGeneration"],
        tie_audio_embeddings=False,
        speech_head_dtype="float32",
        auto_map={
            "AutoConfig": "configuration_funaudiochat.FunAudioChatConfig",
            "AutoModelForSeq2SeqLM": "modeling_export.FACSpeechHeadForConditionalGeneration",
            "AutoProcessor": "processing_funaudiochat.FunAudioChatProcessor",
        },
    )
    config_path.write_text(json.dumps(cfg, indent=2) + "\n")
    dtype = "float32" if policy.config.get("train_backbone") or policy.config.get("backbone_dtype") == "float32" else "bfloat16"
    (stage / "LOAD.md").write_text(
        "Use Transformers 4.52.3 and AutoModelForSeq2SeqLM.from_pretrained(path, "
        f"trust_remote_code=True, torch_dtype=torch.{dtype}). The included local loader "
        "preserves the independent FP32 speech head. Do not re-register the original FAC "
        "class for this checkpoint: its tie_weights() would overwrite trained outputs.\n"
    )
    stage.rename(path)
    return path


def publish_training_state(output, state, metadata, keep_last=3):
    """Publish a complete state before pruning old states; never prune HF weights.

    A temporary extra state is needed during publication. Only the most recent
    ``keep_last`` committed states remain after a successful save.
    """
    if not isinstance(keep_last, int) or keep_last < 1:
        raise ValueError("keep_last must be a positive integer")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(int(p.name.split("-")[1]) > metadata["step"] for p in output.iterdir()
           if re.fullmatch(r"checkpoint-\d+", p.name)):
        raise ValueError("Archive future states before publishing a resumed run")
    for stale in output.glob("checkpoint-*.partial"):
        if stale.is_dir() and not stale.is_symlink():
            shutil.rmtree(stale)
        else:
            stale.unlink()
    final = output / f"checkpoint-{metadata['step']:05d}"
    if final.exists():
        raise FileExistsError("Refusing to overwrite a retained training state")
    stage = final.with_name(final.name + ".partial")
    stage.mkdir()
    torch.save(state, stage / "training_state.pt")
    (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    stage.rename(final)
    pointer = output / "checkpoint-latest.partial"
    pointer.unlink(missing_ok=True)
    pointer.symlink_to(final.relative_to(output), target_is_directory=True)
    os.replace(pointer, output / "checkpoint-latest")
    completed = sorted(
        (p for p in output.iterdir() if re.fullmatch(r"checkpoint-\d+", p.name)
         and p.is_dir() and not p.is_symlink()),
        key=lambda p: int(p.name.split("-")[1]), reverse=True,
    )
    for old in completed[keep_last:]:
        shutil.rmtree(old)
    return output / "checkpoint-latest"
