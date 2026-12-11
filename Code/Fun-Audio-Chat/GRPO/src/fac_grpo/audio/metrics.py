"""Explicit WER normalization and DNSMOS P.835 inference."""

import re
import unicodedata
import numpy as np


def text_units(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = re.sub(r"([\u3400-\u9fff])", r" \1 ", text)
    # English: words; Chinese: individual Han characters (mixed-language WER/CER).
    return re.findall(r"[\u3400-\u9fff]|[^\W_]+(?:'[^\W_]+)*", text, flags=re.UNICODE)


def word_error_rate(reference, hypothesis):
    ref, hyp = text_units(reference), text_units(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + int(r != h)))
        previous = current
    return previous[-1] / len(ref)


class DNSMOS:
    """Microsoft regular DNSMOS P.835 SIG/BAK/OVRL; CPU ONNX, not P.808.

    Official 9.01-second windows and polynomial calibration. Short utterances are
    tiled as in Microsoft's reference implementation; empty/nonfinite audio is
    rejected BEFORE tiling, preventing the reference script's infinite loop.
    """

    def __init__(self, model_path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    @staticmethod
    def prepare_audio(wav, sr):
        import librosa

        audio = np.asarray(wav, dtype=np.float32).reshape(-1)
        if not audio.size or not np.isfinite(audio).all():
            raise ValueError("DNSMOS requires finite non-empty audio")
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        length = int(9.01 * 16000)
        while len(audio) < length:
            audio = np.tile(audio, 2)
        return audio

    @staticmethod
    def window_count(audio):
        return max(1, int(np.floor(len(audio) / 16000) - 9.01) + 1)

    def raw_windows(self, audio, start=0, stop=None):
        length = int(9.01 * 16000)
        hops = self.window_count(audio)
        stop = hops if stop is None else stop
        if not 0 <= start < stop <= hops:
            raise ValueError('Invalid DNSMOS window range')
        raw = []
        for i in range(start, stop):
            segment = audio[i * 16000 : i * 16000 + length]
            if len(segment) == length:
                value = self.session.run(None, {"input_1": segment[None].astype(np.float32)})[0][0]
                raw.append(value)
        return np.asarray(raw)

    @staticmethod
    def calibrate(raw):
        raw = np.asarray(raw)
        result = {
            "sig": np.polyval([-0.08397278, 1.22083953, 0.0052439], raw[:, 0]).mean(),
            "bak": np.polyval([-0.13166888, 1.60915514, -0.39604546], raw[:, 1]).mean(),
            "ovrl": np.polyval([-0.06766283, 1.11546468, 0.04602535], raw[:, 2]).mean(),
        }
        if not all(np.isfinite(x) for x in result.values()):
            raise RuntimeError("Nonfinite DNSMOS result")
        return {k: float(v) for k, v in result.items()}

    def score(self, wav, sr):
        return self.calibrate(self.raw_windows(self.prepare_audio(wav, sr)))
