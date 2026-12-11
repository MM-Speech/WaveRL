"""Official Qwen3-ASR Transformers backend without unused forced-aligner deps.

Uses the upstream backend and the exact prompt/generate recipe from its inference
wrapper. Namespace loading avoids importing the optional Japanese/Korean forced
aligner, which eagerly requires nagisa even when timestamps are never requested.
No transcript/reference is supplied as ASR context.
"""

import importlib.machinery
import sys
import types
from pathlib import Path
import torch


class ASR:
    def __init__(self, model_path, source_root, max_new_tokens=512):
        self.max_new_tokens = max_new_tokens
        package_path = Path(source_root) / "qwen_asr"
        if "qwen_asr" not in sys.modules:
            package = types.ModuleType("qwen_asr")
            package.__path__ = [str(package_path)]
            package.__spec__ = importlib.machinery.ModuleSpec(
                "qwen_asr", loader=None, is_package=True
            )
            package.__spec__.submodule_search_locations = package.__path__
            sys.modules["qwen_asr"] = package
        from qwen_asr.core.transformers_backend import (
            Qwen3ASRConfig,
            Qwen3ASRForConditionalGeneration,
            Qwen3ASRProcessor,
        )
        from transformers import AutoConfig

        AutoConfig.register("qwen3_asr", Qwen3ASRConfig, exist_ok=True)
        self.processor = Qwen3ASRProcessor.from_pretrained(model_path)
        self.model = (
            Qwen3ASRForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="cuda:0",
                attn_implementation="sdpa",
            )
            .eval()
            .requires_grad_(False)
        )

    @torch.no_grad()
    def transcribe(self, wav, sr):
        return self.transcribe_many([(wav, sr)])[0]

    @torch.no_grad()
    def transcribe_many(self, items):
        """Official padded Transformers inference, with no reference-text context."""
        import librosa
        import numpy as np

        if not items:
            return []
        audios = []
        for wav, sr in items:
            audio = np.asarray(wav, dtype=np.float32).reshape(-1)
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            audios.append(audio)
        messages = [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        self.processor.tokenizer.padding_side = "left"
        inputs = self.processor(text=[prompt] * len(audios), audio=audios, return_tensors="pt", padding=True)
        inputs = inputs.to(self.model.device).to(self.model.dtype)
        result = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        ids = result.sequences if hasattr(result, "sequences") else result
        texts = self.processor.batch_decode(
            ids[:, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        # Official output format: language English<asr_text>recognized words.
        return [text.split("<asr_text>", 1)[-1].strip() for text in texts]
