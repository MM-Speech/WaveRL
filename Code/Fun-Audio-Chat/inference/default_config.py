"""WaveRL paper inference settings, loaded from the adjacent settings.json."""

from copy import deepcopy
import json
from pathlib import Path

SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text())

DEFAULT_DEVICE = "cuda:0"
DEFAULT_SEED = None
DEFAULT_SYSTEM_PROMPT = SETTINGS["system_prompt"]
GENERATION_KWARGS = SETTINGS["generation"]
SPEECH_GENERATION_KWARGS = SETTINGS["speech_generation"]
DEFAULT_CONFIG = dict(
    precision="bfloat16",
    device=DEFAULT_DEVICE,
    seed=DEFAULT_SEED,
    explicit_rng_seed_set=False,
    input_sample_rate=16000,
    system_prompt_name="SPOKEN_S2M_PROMPT",
    system_prompt=DEFAULT_SYSTEM_PROMPT,
    generation=GENERATION_KWARGS,
    speech_generation=SPEECH_GENERATION_KWARGS,
    voice_mode="official_default",
    embedding=None,
    token_hop_len=750,
    pre_lookahead_len=3,
    execution_entrypoint=SETTINGS["entrypoint"],
    official_function_body_unmodified=True,
    loader_policy=SETTINGS["loader"],
)


def get_default_config():
    return deepcopy(DEFAULT_CONFIG)


def validate_official_defaults(official):
    assert official.SPOKEN_S2M_PROMPT == DEFAULT_SYSTEM_PROMPT
    assert (
        dict(official.DEFAULT_S2M_GEN_KWARGS, max_new_tokens=2048) == GENERATION_KWARGS
    )
    assert (
        dict(official.DEFAULT_SP_GEN_KWARGS, text_greedy=True)
        == SPEECH_GENERATION_KWARGS
    )


def apply_model_defaults(model):
    """Configure generation defaults without reading or resetting any RNG state."""
    for key, value in GENERATION_KWARGS.items():
        setattr(model.generation_config, key, value)
    model.sp_gen_kwargs.update(SPEECH_GENERATION_KWARGS)
    return get_default_config()
