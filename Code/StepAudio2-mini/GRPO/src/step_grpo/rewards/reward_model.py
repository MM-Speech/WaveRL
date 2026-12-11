"""SMCL teacher reward, content/quality guards, and edge-only silence costs."""

import math
from step_grpo.audio.pauses import pause_cost
from step_grpo.rewards.conditions import teacher_instruction
from step_grpo.audio.text_normalization import VERSION as WER_NORMALIZATION_VERSION

WER_POLICIES = ("all_samples_v1", "cx_nonempty_v1")


def validate_wer_config(config):
    policy = config.get("wer_penalty_policy", "all_samples_v1")
    if policy not in WER_POLICIES:
        raise ValueError(f"Unsupported WER penalty policy: {policy}")
    version = config.get("wer_normalization_version", WER_NORMALIZATION_VERSION)
    if version != WER_NORMALIZATION_VERSION:
        raise ValueError(f"Unsupported WER normalization version: {version}")
    return policy

COMPONENTS = {
    "reward_teacher": "qwen3tts",
    "reward_text": "text_content",
    "reward_wer": "wer_penalty",
    "reward_dnsmos": "dnsmos",
    "reward_temporal": "pause_penalty",
    "reward_internal_pause": "internal_pause_penalty",
    "reward_eos": "non_eos_penalty",
    "reward_clipping": "clipping_penalty",
    "reward_invalid": "invalid_penalty",
}


def invalid_terms(config, wer=0.0):
    terms = dict.fromkeys(COMPONENTS, 0.0)
    terms["reward_invalid"] = float(config["invalid_reward"] - min(1.0, wer))
    return terms


def compose_reward(record, config):
    """Return SMCL and existing guard terms; the internal-pause term is always zero."""
    if config["reward_mode"] != "smcl_v1":
        raise ValueError("Only smcl_v1 is supported in this project")
    activity = record["activity"]
    wer = record["wer"]
    policy = validate_wer_config(config)
    enabled = policy == "all_samples_v1" or bool(teacher_instruction(record.get("c_x")))
    ungated = -config["wer_weight"] * min(config["wer_deficit_cap"], max(0.0, wer - config["wer_target"]))
    record.update(wer_penalty_policy=policy, wer_penalty_enabled=enabled,
                  wer_penalty_ungated=ungated)
    if activity["no_speech"] and wer > config["no_speech_wer_limit"]:
        # Preserve the no-speech validity guard, without an extra WER deduction
        # for c_x-empty samples under the gated policy.
        return invalid_terms(config, wer if enabled else 0.0)

    teacher = record["teacher_logp_per_token"]
    if not math.isfinite(teacher):
        raise ValueError("Nonfinite teacher conditional likelihood")
    temporal = pause_cost(record, config)
    capped = min(config["temporal_excess_cap_seconds"], temporal)
    edge_scale = config["temporal_weight"] * capped / temporal if temporal else 0.0
    # Diagnostic split only: COMPONENTS keeps the single summed temporal term.
    record.update(
        reward_leading_silence=-edge_scale * record["leading_silence_excess_seconds"],
        reward_trailing_silence=-edge_scale * record["trailing_silence_excess_seconds"],
        reward_internal_pause=0.0,
    )
    mos = record["dnsmos_crop"]["ovrl"]
    terms = {
        "reward_teacher": config["teacher_weight"] * teacher,
        # A separate, isolated text-judge actor fills this before advantages.
        "reward_text": 0.0,
        "reward_wer": ungated if enabled else 0.0,
        "reward_dnsmos": -config["dnsmos_weight"] * min(config["dnsmos_deficit_cap"], max(0.0, config["dnsmos_soft_target"] - mos)),
        "reward_temporal": -config["temporal_weight"] * min(config["temporal_excess_cap_seconds"], temporal),
        "reward_internal_pause": 0.0,
        "reward_eos": -config["audio_non_eos_penalty"] * float(record["truncated"]),
        "reward_clipping": -config["clipping_penalty_cap"] * min(1.0, max(0.0, record["clipping_fraction"] - config["clipping_fraction_free"]) / config["clipping_fraction_scale"]),
        "reward_invalid": 0.0,
    }
    if not all(math.isfinite(v) for v in terms.values()):
        raise ValueError("Nonfinite reward component")
    return {k: float(v) for k, v in terms.items()}
