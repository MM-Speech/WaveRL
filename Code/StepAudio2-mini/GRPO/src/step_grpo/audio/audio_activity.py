"""Silero speech boundaries for soft pause costs; never edits teacher audio."""

import numpy as np


def activity(wav, sr, model):
    import librosa
    import torch
    from silero_vad import get_speech_timestamps

    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    audio = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
    segments = get_speech_timestamps(
        torch.from_numpy(audio.copy()),
        model,
        threshold=0.5,
        sampling_rate=16000,
        min_speech_duration_ms=250,
        min_silence_duration_ms=200,
        speech_pad_ms=30,
    )
    duration = len(audio) / 16000
    seconds = [{"start": s["start"] / 16000, "end": s["end"] / 16000} for s in segments]
    speech = sum(s["end"] - s["start"] for s in seconds)
    gaps = [b["start"] - a["end"] for a, b in zip(seconds, seconds[1:])]
    return {
        "speech_seconds": speech,
        "no_speech": not bool(seconds),
        "non_speech_ratio": 1 - speech / duration,
        "leading_non_speech_seconds": seconds[0]["start"] if seconds else duration,
        "trailing_non_speech_seconds": duration - seconds[-1]["end"] if seconds else duration,
        "max_internal_gap_seconds": max(gaps, default=0.0),
        "internal_gaps_seconds": gaps,
        "segments": seconds,
    }

