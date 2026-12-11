"""HF export loader: independent audio output weights and lossless FP32 head.

This file is copied into each export alongside unmodified official FAC modules.
Transformers 4.52 only applies _keep_in_fp32_modules to FP16, not BF16, so the
head is restored directly from the original safetensors after the base load.
"""

from .hf_weights import read_speech_head

from .modeling_funaudiochat import FunAudioChatForConditionalGeneration


def fp32_speech_inputs(module, args, kwargs):
    # Frozen BF16 trunk features enter a separately trained FP32 speech head.
    args = tuple(
        v.float() if i < 2 and hasattr(v, "is_floating_point") and v.is_floating_point() else v
        for i, v in enumerate(args)
    )
    for key in ["inputs_embeds", "audio_embeds"]:
        if kwargs.get(key) is not None:
            kwargs[key] = kwargs[key].float()
    return args, kwargs


class FACSpeechHeadForConditionalGeneration(FunAudioChatForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        self.audio_invert_tower.register_forward_pre_hook(fp32_speech_inputs, with_kwargs=True)

    def tie_weights(self):
        # Never overwrite learned speech output weights with frozen input tokens.
        return self.language_model.tie_weights()

    def generate(self, *args, **kwargs):
        head = self.audio_invert_tower
        try:
            return super().generate(*args, **kwargs)
        finally:
            # Upstream replaces forward during generation; restore for reuse.
            head.__dict__.pop("forward", None)
            head.crq_past_key_values = None
            head.crq_audio_embeds = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        model.audio_invert_tower.float()
        model.audio_invert_tower.load_state_dict(read_speech_head(pretrained_model_name_or_path))
        assert (
            model.audio_invert_tower.lm_head.weight.data_ptr()
            != model.audio_tower.embed_tokens.weight.data_ptr()
        )
        return model
