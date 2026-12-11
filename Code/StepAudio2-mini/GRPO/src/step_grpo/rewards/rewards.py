"""Cross-codec teacher likelihood plus explicit intelligibility/quality guards."""

import time
import sys
import numpy as np
import soundfile as sf
from step_grpo.audio.asr import ASR
from step_grpo.audio.metrics import DNSMOS, word_error_rate
from step_grpo.rewards.teacher import Qwen3TTSTeacher
from step_grpo.rewards.reward_model import compose_reward, invalid_terms, validate_wer_config
from step_grpo.audio.text_normalization import normalized_wer
from step_grpo.rewards.teacher_mask import quiet_frame_weights, aggregate_teacher_logps
from step_grpo.rewards.conditions import teacher_instruction
from step_grpo.audio.audio_metrics import candidate_identity, read_audio, measure_audio, submit_audio_metrics, resolve_audio_metrics


class RewardEvaluator:
    def __init__(self, config, audio_workers=None):
        self.config = config
        self.audio_workers = audio_workers or []
        # Resolve lightweight scoring dependencies before loading GPU models.
        # Their sources live alongside the official FAC repo, outside GRPO.
        if config.get("reward_mode") != "smcl_v1" or config.get("log_condition_gain", False):
            raise ValueError("This project trains with SMCL, without a baseline teacher pass")
        validate_wer_config(config)
        sys.path.insert(0, config["vad_source"])
        from silero_vad import load_silero_vad
        from transformers.models.whisper.english_normalizer import EnglishNumberNormalizer

        self.vad = None if self.audio_workers else load_silero_vad(onnx=True)
        self.number_normalizer = EnglishNumberNormalizer()
        self.teacher = Qwen3TTSTeacher(
            config["teacher_model"],
            speaker=config.get("teacher_speaker", "Vivian"),
            device="cuda:0",
            source_root=config["tts_source"],
        )
        self.asr = ASR(config["asr_model"], config["asr_source"],
                       max_new_tokens=config.get("asr_max_new_tokens", 512))
        self.dnsmos = None if self.audio_workers else DNSMOS(config["dnsmos_model"])

    def score(self, candidate):
        return self.score_versioned(candidate)

    def score_versioned(self, candidate, pretranscribed=None, asr_seconds=None, audio_future=None):
        started = time.time()
        condition = teacher_instruction(candidate.get("c_x"))
        result = dict(candidate, c_x=condition, valid=False, reward_mode=self.config["reward_mode"],
                      teacher_condition_mode="text_speaker_with_instruction" if condition else "text_speaker_only")
        result.update(invalid_terms(self.config))
        result["reward"] = sum(result[k] for k in invalid_terms(self.config))

        def invalid(reason):
            result.update(invalid_reason=reason, score_seconds=time.time() - started)
            return result

        wav, sr, error = read_audio(candidate)
        if error is not None:
            return invalid(error)
        tick = time.time()
        transcript = self.asr.transcribe(wav, sr) if pretranscribed is None else pretranscribed
        result["time_asr_seconds"] = time.time() - tick if asr_seconds is None else asr_seconds
        normalized = normalized_wer(
            candidate["text"], transcript, self.number_normalizer, language="en"
        )
        if audio_future is None:
            audio_metrics = measure_audio(wav, sr, self.vad, self.dnsmos)
        else:
            tick = time.time()
            audio_metrics = dict(resolve_audio_metrics(audio_future, candidate))
            result['time_audio_metrics_wait_seconds'] = time.time()-tick
            if tuple(audio_metrics.pop('identity')) != candidate_identity(candidate):
                raise RuntimeError('CPU audio measurements belong to another candidate')
            if audio_metrics.pop('invalid_reason') is not None:
                raise RuntimeError('Waveform changed between CPU and GPU scoring')
        result.update(audio_metrics)
        result.update(
            asr_text=transcript, wer=normalized["wer"],
            wer_raw=word_error_rate(candidate["text"], transcript),
            wer_normalization=normalized,
            clipping_fraction=float(np.mean(np.abs(wav) >= self.config["clipping_amplitude_threshold"])),
        )
        tick = time.time()
        codes = self.teacher.encode(wav, sr=sr)
        result["time_teacher_encode_seconds"] = time.time() - tick
        if codes.shape[1] < 8:
            return invalid("fewer than 8 teacher codec frames")
        # One full-context teacher pass. Only the final mean excludes quiet frames.
        self.teacher.language = "English"
        tick = time.time()
        details = self.teacher.score_details(wav, candidate["text"], condition, z=codes)
        result["time_teacher_likelihood_seconds"] = time.time() - tick
        tick = time.time()
        parameters = dict(self.config["smcl"])
        minimum_frames = parameters.pop("minimum_effective_frames")
        mask = quiet_frame_weights(wav, sr, details["frames"], **parameters)
        matrix, weights = details["token_logps"], mask["hard"]
        kept = float(weights.sum())
        raw_score = float(np.asarray(matrix, dtype=np.float64).mean())
        result.update(
            teacher_raw_logp_per_token=raw_score,
            teacher_raw_logp_per_frame=raw_score * self.teacher.G,
            teacher_frames=details["frames"], teacher_raw_codebooks=details["groups"],
            smcl_kept_frames=int(kept), smcl_masked_frames=int(len(weights) - kept),
            smcl_masked_fraction=float(1.0 - kept / len(weights)),
            smcl_quiet_seconds=float(sum(i["end"] - i["start"] for i in mask["intervals"])),
            smcl_intervals=mask["intervals"], smcl_threshold_rms=float(mask["threshold"]),
            smcl_parameters=self.config["smcl"],
        )
        if kept < minimum_frames:
            return invalid("fewer than minimum effective SMCL frames")
        score = aggregate_teacher_logps(matrix, weights)
        if score is None:
            return invalid("insufficient effective SMCL frames")
        result.update(
            teacher_logp_per_token=score, teacher_smcl_logp_per_token=score,
            teacher_logp_per_frame=score * self.teacher.G,
            teacher_codebooks=(np.asarray(matrix, dtype=np.float64) * weights).sum(1).tolist(),
            smcl_delta=score - raw_score,
            time_teacher_mask_seconds=time.time() - tick,
        )
        result["teacher_codebooks"] = [value / kept for value in result["teacher_codebooks"]]
        terms = compose_reward(result, self.config)
        result.update(**terms, reward=float(sum(terms.values())),
                      valid=terms["reward_invalid"] == 0.0, score_seconds=time.time() - started)
        if not result["valid"]:
            result["invalid_reason"] = "VAD no speech and normalized WER > 0.3"
        return result

    def score_many(self, candidates, audio_futures=None):
        if audio_futures is None:
            audio_futures = [None] * len(candidates)
            if getattr(self, 'audio_workers', None):
                audio_futures = submit_audio_metrics(candidates,self.audio_workers,self.config['group_size'],
                                                    self.config.get('dnsmos_window_chunk_size',0))
        if len(audio_futures)!=len(candidates):
            raise ValueError('Audio future count differs from candidate count')
        batch_size = self.config.get("asr_batch_size", 1)
        if batch_size <= 1:
            return [self.score_versioned(c, audio_future=f) for c, f in zip(candidates, audio_futures)]
        transcripts = {}
        eligible = []
        for index, candidate in enumerate(candidates):
            if candidate["text"].strip() and candidate["duration"] >= .3:
                wav, sr = sf.read(candidate["wav_path"], dtype="float32")
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                if len(wav) and np.isfinite(wav).all() and np.sqrt(np.mean(wav**2)) >= 1e-5:
                    eligible.append((index, wav, sr))
        # Length buckets reduce padding without changing candidate order in output.
        eligible.sort(key=lambda x: len(x[1]) / x[2])
        for start in range(0, len(eligible), batch_size):
            batch = eligible[start:start + batch_size]
            tick = time.time()
            texts = self.asr.transcribe_many([(wav, sr) for _, wav, sr in batch])
            seconds = (time.time() - tick) / len(batch)
            for (index, _, _), transcript in zip(batch, texts):
                transcripts[index] = (transcript, seconds)
        return [self.score_versioned(c, *transcripts[i], audio_future=audio_futures[i]) if i in transcripts
                else self.score_versioned(c, audio_future=audio_futures[i])
                for i, c in enumerate(candidates)]
