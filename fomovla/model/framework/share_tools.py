import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from omegaconf import OmegaConf


def read_mode_config(checkpoint):
    path = Path(checkpoint)
    folder = path if path.is_dir() else path.parent
    if folder.name == 'checkpoints':
        folder = folder.parent
    return OmegaConf.load(folder / 'config.yaml'), json.loads((folder / 'dataset_statistics.json').read_text(encoding='utf-8'))




def load_weights(path):
    if path.suffix == '.safetensors':
        return load_file(str(path))
    return torch.load(path, map_location='cpu', weights_only=True)


def append_state(instructions, states):
    result = []
    for instruction, state in zip(instructions, states, strict=True):
        indices = np.digitize(state[0], np.linspace(-1, 1, 257)[:-1]) - 1
        result.append(f"{instruction} [STATE] {' '.join(map(str, indices))} [ACTION]")
    return result
