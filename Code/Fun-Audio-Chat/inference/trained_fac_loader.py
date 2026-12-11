"""Load FAC RL exports without tying away their independently trained audio head.

This loader is for the FACSpeechHeadForConditionalGeneration HF exports used by
fac-ours and fac-acoustics-only. Generation parameters remain owned by callers.
No checkpoint files or installed packages are changed.
"""

from pathlib import Path
import hashlib
import json
from default_config import DEFAULT_DEVICE, apply_model_defaults

LOADER_POLICY = "preserve-independent-head-bf16-v2"


def bf16_speech_inputs(module, args, kwargs):
    """Replace the export's FP32 input hook after explicitly casting to BF16."""
    dtype = module.lm_head.weight.dtype
    args = tuple(
        (
            value.to(dtype=dtype)
            if index < 2
            and hasattr(value, "is_floating_point")
            and value.is_floating_point()
            else value
        )
        for index, value in enumerate(args)
    )
    for key in ("inputs_embeds", "audio_embeds"):
        if kwargs.get(key) is not None:
            kwargs[key] = kwargs[key].to(dtype=dtype)
    return args, kwargs


def verify_loaded_tensors(model, checkpoint, require_independent_head=True):
    """Compare every actual loaded tensor with the checkpoint rounded to BF16."""
    import torch
    from safetensors import safe_open

    checkpoint = Path(checkpoint)
    mapping = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    state = model.state_dict()
    assert set(state) == set(mapping), "Loaded tensor names differ from checkpoint"
    head = model.audio_invert_tower
    shared = (
        head.lm_head.weight.data_ptr()
        == model.audio_tower.embed_tokens.weight.data_ptr()
    )
    if require_independent_head:
        assert (
            not shared
        ), "Trained speech output head was tied to input audio embeddings"
    checked, head_checked = 0, 0
    for shard in sorted(set(mapping.values())):
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                actual = state[key]
                if actual.is_floating_point():
                    assert actual.dtype == torch.bfloat16, (key, actual.dtype)
                source = handle.get_tensor(key)
                expected = source.to(dtype=actual.dtype)
                assert tuple(actual.shape) == tuple(source.shape), key
                assert torch.equal(
                    actual.detach().cpu(), expected
                ), f"Loaded checkpoint value mismatch: {key}"
                checked += 1
                head_checked += key.startswith("audio_invert_tower.")
                del source, expected
        print(
            json.dumps(
                dict(event="checkpoint_tensors_verified", shard=shard, checked=checked)
            ),
            flush=True,
        )
    assert checked == len(mapping) == 1205
    assert head_checked == 314
    fingerprint = hashlib.sha256(
        head.lm_head.weight.detach()
        .cpu()
        .contiguous()
        .reshape(-1)[:16384]
        .view(torch.uint16)
        .numpy()
        .tobytes()
    ).hexdigest()
    return dict(
        loader_policy=LOADER_POLICY,
        model_class=type(model).__name__,
        precision="bfloat16",
        actual_checkpoint_tensors_checked=checked,
        actual_speech_head_tensors_checked=head_checked,
        all_tensor_values_match_checkpoint_bf16=True,
        independent_speech_head_preserved=not shared,
        head_and_input_embeddings_share_storage=shared,
        independent_speech_head_required=require_independent_head,
        bf16_head_fingerprint=fingerprint,
        checkpoint_files_modified=False,
    )


def load_trained_fac(checkpoint, device=DEFAULT_DEVICE):
    """Return (model, processor, verification) for a trusted local FAC RL export.

    trust_remote_code=True selects the export's own loader, which preserves the
    independent learned output matrix and restores its original FP32 head. Only
    after that restoration do we convert the head and its input hook to BF16,
    matching the existing fac-ours-250step-bf16 experiment.
    """
    import torch
    from transformers import AutoModelForSeq2SeqLM
    from funaudiochat.processing_funaudiochat import FunAudioChatProcessor

    checkpoint = Path(checkpoint).resolve()
    config = json.loads((checkpoint / "config.json").read_text())
    assert (
        config.get("auto_map", {}).get("AutoModelForSeq2SeqLM")
        == "modeling_export.FACSpeechHeadForConditionalGeneration"
    ), "Expected an independent-head FAC RL export"
    assert config.get("tie_audio_embeddings") is False
    processor = FunAudioChatProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=device,
            local_files_only=True,
        )
        .eval()
        .requires_grad_(False)
    )
    assert type(model).__name__ == "FACSpeechHeadForConditionalGeneration"
    head = model.audio_invert_tower
    assert all(parameter.dtype == torch.float32 for parameter in head.parameters())
    hooks = [
        key
        for key, hook in head._forward_pre_hooks.items()
        if getattr(hook, "__name__", "") == "fp32_speech_inputs"
    ]
    assert len(hooks) == 1 and hooks[0] in head._forward_pre_hooks_with_kwargs
    head._forward_pre_hooks[hooks[0]] = bf16_speech_inputs
    head.to(dtype=torch.bfloat16)
    verification = verify_loaded_tensors(model, checkpoint)
    verification["default_inference_config"] = apply_model_defaults(model)
    return model, processor, verification
