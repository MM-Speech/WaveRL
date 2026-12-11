"""Read only FP32 speech-head tensors from a sharded HF export."""

import json
from pathlib import Path
from safetensors import safe_open


def read_speech_head(directory):
    directory = Path(directory)
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        shards = sorted({v for k, v in mapping.items() if k.startswith("audio_invert_tower.")})
    else:
        shards = ["model.safetensors"]
    state = {}
    prefix = "audio_invert_tower."
    for shard in shards:
        with safe_open(directory / shard, framework="pt", device="cpu") as stream:
            for key in stream.keys():
                if key.startswith(prefix):
                    state[key[len(prefix) :]] = stream.get_tensor(key)
    if not state:
        raise ValueError("Export contains no speech-head weights")
    return state
