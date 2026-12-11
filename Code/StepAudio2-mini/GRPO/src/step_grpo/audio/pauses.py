"""Edge silence costs. Internal gaps are measured, never independently penalized."""

import math
from step_grpo.audio.pacing import CLASSIFIER_VERSION, classify


def explicit_slow_instruction(condition):
    """Ambiguous or negated instructions use the normal pause budget."""
    return classify(condition)["decision"] == "explicit_slow_candidate"


def internal_gaps(activity):
    """Read every VAD gap, including from older records with only segments."""
    if "internal_gaps_seconds" in activity:
        gaps = activity["internal_gaps_seconds"]
    else:
        segments = activity["segments"]
        gaps = [b["start"] - a["end"] for a, b in zip(segments, segments[1:])]
    if any(not math.isfinite(gap) or gap < 0 for gap in gaps):
        raise ValueError("Internal VAD gaps must be finite, nonnegative durations")
    return gaps


def validate_pause_config(config):
    """Reject stale configs that could silently restore the removed objective."""
    if config.get("internal_pause") is not None:
        raise ValueError("Internal pause penalties are removed from this project")
    if config["pause_policy_version"] != "edges_only_v1":
        raise ValueError("Only edges_only_v1 is supported")
    if config["pause_classifier_version"] != "disabled":
        raise ValueError("SMCL edge-only penalties do not classify pacing instructions")
    budgets = config["pause_budgets_seconds"]["default"]
    if len(budgets) != 3 or budgets[2] is not None:
        raise ValueError("Internal pause budget must be disabled (null)")
    return budgets


def pause_cost(record, config):
    """Return excess seconds; the caller applies the unchanged weight and cap."""
    budgets = validate_pause_config(config)
    activity = record["activity"]
    gaps = internal_gaps(activity)
    leading = max(0.0, activity["leading_non_speech_seconds"] - budgets[0])
    trailing = max(0.0, activity["trailing_non_speech_seconds"] - budgets[1])
    if activity["no_speech"] and record["wer"] <= config["wer_target"]:
        leading = trailing = 0.0
    total = leading + trailing
    record.update(
        pause_policy_version=config["pause_policy_version"],
        pause_profile="edges_only",
        pause_budget_revision=config.get("pause_budget_revision", "initial"),
        pause_classifier_version="disabled",
        pause_rule_decision="internal_penalty_disabled",
        pause_rule_evidence=[],
        pause_budgets_seconds=budgets,
        internal_pause_seconds=sum(gaps),
        internal_pause_count=len(gaps),
        internal_pause_over_budget_count=0,
        internal_pause_excess_seconds=0.0,
        leading_silence_excess_seconds=leading,
        trailing_silence_excess_seconds=trailing,
        temporal_excess_seconds=total,
    )
    return total
