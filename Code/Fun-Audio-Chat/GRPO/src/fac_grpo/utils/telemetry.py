"""Charts, captions and tables all consume the exact optimized reward records."""

import random
import numpy as np
from fac_grpo.rewards.reward_model import COMPONENTS
from fac_grpo.rewards.text_reward import SCORE_VALUES


def summarize(records, updates, step, seconds, consumed, row_count, microsteps):
    valid = [r for r in records if r["valid"]]
    metric = {
        "step": step,
        "reward/mean": float(np.mean([r["reward"] for r in records])),
        "reward/std": float(np.std([r["reward"] for r in records])),
        "quality/valid_fraction": len(valid) / len(records),
        "rollout/duration_mean": float(np.mean([r["duration"] for r in records])),
        "rollout/truncated_fraction": float(np.mean([r["truncated"] for r in records])),
        "time/step_seconds": seconds,
        "progress/epoch": consumed / row_count,
        "progress/prompts_seen": consumed,
        "progress/microsteps_this_update": microsteps,
    }
    for source, name in COMPONENTS.items():
        values = [r.get(source, 0.0) for r in records]
        metric["reward_components/" + name] = float(np.mean(values))
        metric["reward_components_std/" + name] = float(np.std(values))
    text_records = [r for r in records if r.get("text_judge_status") in ("ok", "fallback")]
    text_scores = [r["text_judge_score"] for r in text_records]
    if text_scores:
        metric["text_judge/fallback_fraction"] = sum(r["text_judge_status"] == "fallback" for r in text_records) / len(text_records)
        metric["text_judge/score_mean"] = float(np.mean(text_scores))
        for score in SCORE_VALUES:
            metric[f"text_judge/score_{score:g}_fraction"] = text_scores.count(score) / len(text_scores)
        metric["text_judge/cache_hit_fraction"] = float(np.mean([r.get("text_judge_cache_hit", False) for r in text_records]))
        metric["text_judge/seconds"] = float(sum(r.get("time_text_judge_seconds", 0.0) for r in records))
        masses = [r["text_judge_allowed_token_mass"] for r in records if r.get("text_judge_allowed_token_mass") is not None]
        if masses:
            metric["text_judge/allowed_label_mass_mean"] = float(np.mean(masses))
        groups = {}
        for r in records:
            groups.setdefault((r["microstep"], r["rank"]), []).append(r)
        usable = [g for g in groups.values() if all(r.get("text_judge_status") in ("ok", "fallback") for r in g)]
        if usable:
            metric["text_judge/groups_with_distinct_scores_fraction"] = float(np.mean([len({r['text_judge_score'] for r in group}) > 1 for group in usable]))
            metric["text_judge/groups_with_identical_text_fraction"] = float(np.mean([len({r['text'] for r in group}) == 1 for group in usable]))
            metric["text_judge/group_reward_std_mean"] = float(np.mean([np.std([r['reward_text'] for r in group]) for group in usable]))
    named = [r for r in records if "student_prompt_name" in r]
    if named:
        metric["prompt/default_fraction"] = float(np.mean([r['student_prompt_name'] == 'DEFAULT_S2M_PROMPT' for r in named]))
    wer_gated = [r for r in records if "wer_penalty_enabled" in r]
    if wer_gated:
        metric["quality/wer_penalty_enabled_fraction"] = float(np.mean([r['wer_penalty_enabled'] for r in wer_gated]))
    metric["reward/component_sum_error"] = max(
        abs(r["reward"] - sum(r.get(k, 0.0) for k in COMPONENTS)) for r in records
    )
    if metric["reward/component_sum_error"] > 1e-8:
        raise ValueError("Logged components do not add up to the optimized reward")
    for key in ["teacher_logp_per_token", "teacher_logp_per_frame", "teacher_raw_logp_per_token",
                "teacher_raw_logp_per_frame", "teacher_smcl_logp_per_token", "smcl_delta",
                "smcl_kept_frames", "smcl_masked_frames", "smcl_masked_fraction", "smcl_quiet_seconds"]:
        values = [r[key] for r in records if key in r]
        if values:
            metric["teacher/" + key] = float(np.mean(values))
            metric["teacher_std/" + key] = float(np.std(values))
    for key in ["wer", "wer_raw", "clipping_fraction", "temporal_excess_seconds",
                "internal_pause_seconds", "internal_pause_count",
                "internal_pause_over_budget_count", "internal_pause_excess_seconds",
                "leading_silence_excess_seconds", "trailing_silence_excess_seconds",
                "internal_pause_word_count", "internal_pause_budget_seconds",
                "internal_pause_eligible", "internal_pause_over_budget", "internal_pause_saturated",
                "internal_pause_raw_penalty", "internal_pause_group_scale",
                "internal_pause_group_raw_range", "internal_pause_group_teacher_range",
                "internal_pause_group_final_range"]:
        values = [r[key] for r in records if key in r]
        if values:
            metric["quality/" + key] = float(np.mean(values))
    for edge in ["leading_silence", "trailing_silence", "internal_pause"]:
        values = [r["reward_" + edge] for r in records if "reward_" + edge in r]
        if values:
            metric["reward_diagnostics/" + edge] = float(np.mean(values))
    for key in ["time_asr_seconds", "time_vad_seconds", "time_dnsmos_seconds",
                "time_teacher_encode_seconds", "time_teacher_likelihood_seconds", "time_teacher_mask_seconds"]:
        values = [r[key] for r in records if key in r]
        if values:
            metric["scorer/" + key] = float(np.mean(values))
    for mode in ["dnsmos", "dnsmos_crop"]:
        for component in ["ovrl", "sig", "bak"]:
            values = [r[mode][component] for r in records if mode in r]
            if values:
                metric[f"quality/{mode}_{component}"] = float(np.mean(values))
    for key in ["leading_non_speech_seconds", "trailing_non_speech_seconds",
                "max_internal_gap_seconds", "non_speech_ratio", "no_speech"]:
        values = [r["activity"][key] for r in records if "activity" in r]
        if values:
            metric["quality/" + key] = float(np.mean(values))
    for key in {k for u in updates for k in u}:
        metric["train/" + key] = float(np.mean([u[key] for u in updates if key in u]))
    return metric


def select_sample_groups(records, step, group_count=2, group_size=4, seed=42):
    """Choose complete question groups, independently of their reward values."""
    if group_count < 1 or group_size < 1:
        raise ValueError("Sample group count and group size must be positive")
    groups = {}
    for r in records:
        groups.setdefault((r["microstep"], r["rank"]), []).append(r)
    complete = sorted(
        key for key, group in groups.items()
        if len(group) == group_size and {r["candidate"] for r in group} == set(range(group_size))
    )
    chosen = sorted(random.Random(seed + step).sample(complete, min(group_count, len(complete))))
    return [r for key in chosen for r in sorted(groups[key], key=lambda r: r["candidate"])]


