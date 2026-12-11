"""Validate a complete resume point and isolate the abandoned future timeline."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import uuid


RESUME_KEYS = (
    "student_model", "teacher_model", "asr_model", "student_workers", "grad_accum",
    "group_size", "seed", "data", "speech_temperature", "max_new_tokens",
    "min_audio_tokens", "vocoder_seed", "learning_rate", "kl_beta", "clip_epsilon",
    "max_grad_norm", "update_iterations", "speech_sampling_version", "reward_mode",
    "teacher_weight", "teacher_speaker", "wer_weight", "dnsmos_weight", "wer_target",
    "wer_deficit_cap", "wer_penalty_policy", "wer_normalization_version", "dnsmos_soft_target", "dnsmos_deficit_cap", "temporal_weight",
    "temporal_excess_cap_seconds", "pause_policy_version", "pause_classifier_version",
    "pause_budget_revision", "pause_budgets_seconds", "audio_non_eos_penalty",
    "clipping_amplitude_threshold", "clipping_fraction_free", "clipping_fraction_scale",
    "clipping_penalty_cap", "no_speech_wer_limit", "invalid_reward", "smcl", "internal_pause",
    "batch_tail_policy", "batch_normalization_version",
    "student_prompt_policy", "text_reward", "speaker_wav", "sampling_top_p", "sampling_top_k", "sampling_repetition_penalty",
    "training_scope", "train_backbone", "train_input_audio", "text_greedy", "joint_policy_version", "optimizer_type",
    "backbone_dtype", "input_audio_dtype", "reference_storage",
)


def validate_resume_config(saved, current):
    for key in RESUME_KEYS:
        if saved.get(key) != current.get(key):
            raise ValueError(f"Resume configuration changed: {key}; restore the saved config")


def validate_resume_state(checkpoint, config, metadata):
    """Deserialize before moving any outputs. No GPU allocation is needed."""
    import torch

    state = torch.load(Path(checkpoint) / "training_state.pt", map_location="cpu", weights_only=False, mmap=True)
    if state.get('format_version') == 3:
        from step_grpo.checkpointing.joint_checkpoint import validate_joint_state
        return validate_joint_state(checkpoint, state, config, metadata)
    raise ValueError('Step-Audio full training requires a complete version 3 state')


def prepare_resume(output, checkpoint, metadata):
    """Archive future outputs before restoring a chosen retained state.

    The caller holds the training lock and has already validated the payload.
    Only this run's files move. Selected and earlier states remain active.
    """
    output, checkpoint = Path(output).resolve(), Path(checkpoint).resolve()
    states = output / "checkpoints/state"
    if not checkpoint.is_relative_to(states.resolve()):
        raise ValueError("Select a retained checkpoint inside this run's checkpoints/state")
    step, cursor = metadata["step"], metadata["microstep_cursor"]
    if not (checkpoint / "training_state.pt").is_file():
        raise FileNotFoundError("Resume needs a full training state, not an HF export")
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    archive = output / "history" / ("recovery-" + tag)
    archive.mkdir(parents=True)
    moved = []
    discarded_states = []

    def move(path):
        destination = archive / path.relative_to(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), destination)
        moved.append(str(path.relative_to(output)))

    pointer = states / "checkpoint-latest.partial"
    pointer.unlink(missing_ok=True)
    pointer.symlink_to(checkpoint.relative_to(states), target_is_directory=True)
    os.replace(pointer, states / "checkpoint-latest")
    for relative, pattern, limit in (
        ("audio", r"step-(\d+)", cursor),
        ("logs/rewards", r"step-(\d+)\.json", step),
        ("web/samples", r"step-(\d+)\.(?:json|html)", step),
        ("web/data", r"step-(\d+)\.js", step),
        ("checkpoints/hf", r"checkpoint-(\d+)(?:\.partial)?", step),
        ("checkpoints/state", r"checkpoint-(\d+)(?:\.partial)?", step),
    ):
        for path in (output / relative).glob("*"):
            match = re.fullmatch(pattern, path.name)
            if match and int(match.group(1)) > limit:
                if relative == "checkpoints/state":
                    # Keep diagnostic metadata, not hidden fourth/fifth full states.
                    destination = archive / path.relative_to(output)
                    destination.mkdir(parents=True, exist_ok=True)
                    if (path / "metadata.json").is_file():
                        shutil.copy2(path / "metadata.json", destination / "metadata.json")
                    shutil.rmtree(path)
                    discarded_states.append(str(path.relative_to(output)))
                else:
                    move(path)
    for relative, key, limit in (("logs/metrics.jsonl", "step", step),
                                 ("logs/scored_microsteps.jsonl", "microstep", cursor)):
        path = output / relative
        if not path.exists():
            continue
        raw = path.read_text()
        destination = archive / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(raw)
        kept = []
        for line in raw.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # An interrupted final append remains in the archive.
            if isinstance(row, dict) and isinstance(row.get(key), int) and row[key] <= limit:
                kept.append(row)
        temporary = path.with_suffix(path.suffix + ".resume-partial")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept))
        os.replace(temporary, path)
        if key == "step":
            latest = output / "logs/latest_metrics.json"
            latest.unlink(missing_ok=True)
            if kept:
                latest.write_text(json.dumps(kept[-1], indent=2) + "\n")
    for relative in ("config/resolved_config.json", "logs/status.json", "logs/actors.json",
                     "logs/collective_check.json", "logs/replay_checks.json", "logs/rng_restored.json",
                     "logs/driver-live.log", "logs/ray_job_status.json", "logs/run_summary.json",
                     "logs/SUCCESS", "logs/final_freeze_audit.json", "web/latest_samples.json",
                     "web/data/state.js", "web/index.html"):
        path = output / relative
        if path.exists():
            move(path)
    (output / "logs/run_id.txt").write_text(metadata["run_id"] + "\n")
    report = dict(resume_step=step, microstep_cursor=cursor, checkpoint=str(checkpoint),
                  archived=moved, discarded_future_training_states=discarded_states,
                  archive=str(archive))
    (archive / "resume.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
