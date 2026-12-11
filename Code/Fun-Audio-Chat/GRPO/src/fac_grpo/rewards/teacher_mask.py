"""Experimental reward masks for high-confidence quiet waveform intervals.

The full waveform is encoded/scored first. Masks affect only reward aggregation,
never teacher context, waveform samples, student likelihoods, BOS or EOS.
Temporal attribution is approximate: codec receptive fields overlap boundaries.
"""
import numpy as np


def quiet_frame_weights(wav, sample_rate, frames, frame_seconds=0.08,
                        relative_db=-42.0, minimum_quiet=0.12, boundary_margin=0.02,
                        hard_exclusion_coverage=0.8):
    if not 0 < hard_exclusion_coverage <= 1:
        raise ValueError("Invalid quiet coverage threshold")
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if not len(wav) or not np.isfinite(wav).all():
        raise ValueError("Empty or nonfinite waveform")
    duration = len(wav) / sample_rate
    if abs(frames - int(np.ceil(duration / frame_seconds))) > 1:
        raise ValueError("Codec frame count does not match configured temporal rate")
    hop = max(1, round(sample_rate * 0.01))
    width = max(hop, round(sample_rate * 0.02))
    starts = np.arange(0, max(1, len(wav) - width + 1), hop)
    ends = np.minimum(starts + width, len(wav))
    cumulative = np.r_[0.0, np.cumsum(wav.astype(np.float64) ** 2)]
    rms = np.sqrt((cumulative[ends] - cumulative[starts]) / (ends - starts))
    threshold = max(1e-5, float(np.percentile(rms, 90)) * 10 ** (relative_db / 20))
    transitions = np.diff(np.r_[False, rms < threshold, False].astype(np.int8))
    intervals = []
    for left, right in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
        begin = starts[left] / sample_rate
        end = min(duration, (starts[right - 1] + width) / sample_rate)
        if end - begin < minimum_quiet:
            continue
        kind = "leading" if begin <= 0.02 else "trailing" if end >= duration - 0.02 else "internal"
        # Keep uncertain transitions next to vocal events; outer edges have no transition.
        begin = 0.0 if begin <= 0.02 else begin + boundary_margin
        end = duration if end >= duration - 0.02 else end - boundary_margin
        if end > begin:
            intervals.append(dict(start=float(begin), end=float(end), kind=kind))
    left = np.arange(frames) * frame_seconds
    right = np.minimum(left + frame_seconds, duration)
    valid_width = np.maximum(right - left, 1e-9)
    quiet_coverage = np.zeros(frames)
    for interval in intervals:
        overlap = np.maximum(0.0, np.minimum(right, interval['end']) - np.maximum(left, interval['start']))
        quiet_coverage += overlap / valid_width
    quiet_coverage = np.clip(quiet_coverage, 0.0, 1.0)
    soft = 1.0 - quiet_coverage
    hard = (quiet_coverage < hard_exclusion_coverage).astype(float)
    soft[right <= left] = 0.0
    hard[right <= left] = 0.0
    return dict(soft=soft, hard=hard, quiet_coverage=quiet_coverage,
                intervals=intervals, threshold=threshold, duration=duration,
                frame_seconds=frame_seconds, minimum_quiet=minimum_quiet,
                boundary_margin=boundary_margin, relative_db=relative_db)


def aggregate_teacher_logps(token_logps, weights):
    """Mean over codebooks and effective frames; silence must not become reward 0."""
    matrix = np.asarray(token_logps, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1:] != weights.shape:
        raise ValueError("Expected codebooks x frames and one weight per frame")
    if not np.isfinite(matrix).all() or not np.isfinite(weights).all():
        raise ValueError("Nonfinite scores or weights")
    if np.any((weights < 0) | (weights > 1)):
        raise ValueError("Weights outside [0, 1]")
    if weights.sum() < 3:
        return None
    return float((matrix.mean(axis=0) * weights).sum() / weights.sum())
