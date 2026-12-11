"""HF exports and a bounded set of atomically published training states."""

import json
import os
from pathlib import Path
import random
import re
import shutil

import numpy as np
import torch


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])




def export_huggingface(policy, path):
    """Keep the original shard layout and all public StepAudio inference assets."""
    from safetensors.torch import save_file
    from collections import defaultdict
    base = Path(policy.config['student_model'])
    layout = json.loads((base / 'model.safetensors.index.json').read_text())
    state = policy.model.state_dict()
    if set(state) != set(layout['weight_map']):
        raise ValueError('Policy state differs from original Step-Audio tensor manifest')
    stage = path.with_name(path.name + '.partial')
    if path.exists():
        raise FileExistsError(path)
    stage.mkdir()
    groups = defaultdict(list)
    for name, shard in layout['weight_map'].items():
        groups[shard].append(name)
    for shard, names in groups.items():
        tensors = {name: state[name].detach().cpu().contiguous() for name in names}
        save_file(tensors, str(stage / shard), metadata={'format':'pt'})
    for source in base.iterdir():
        if source.name.startswith('.') or source.name in groups or source.name == 'model.safetensors.index.json':
            continue
        if source.is_dir():
            shutil.copytree(source, stage / source.name)
        else:
            shutil.copy2(source, stage / source.name)
    layout['metadata']['total_size'] = sum(t.numel()*t.element_size() for t in state.values())
    (stage/'model.safetensors.index.json').write_text(json.dumps(layout, indent=2)+'\n')
    stage.rename(path)
    return path
