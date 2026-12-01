from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
from benchmarks.libero import data_registry as libero
from benchmarks.robocasa import data_registry as robocasa
from .gr00t_lerobot.episodes import EpisodeDataset, read_json


class EpisodeMixture(Dataset):
    def __init__(self, datasets, weights, seed):
        self.datasets = datasets
        weights = np.asarray(weights, dtype=np.float64)
        if not (weights > 0).all() or not (weights == 1).any():
            raise ValueError('Expected positive mixture weights and a primary dataset of weight one')
        self.probability = weights / weights.sum()
        self.length = int(max(len(dataset) / prob for dataset, weight, prob in zip(datasets, weights, self.probability, strict=True) if weight == 1))
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return self.length

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        rng = np.random.default_rng([self.seed, self.epoch, index])
        dataset = self.datasets[rng.choice(len(self.datasets), p=self.probability)]
        episode = rng.integers(len(dataset.episodes))
        start = dataset.ends[episode - 1] if episode else 0
        return dataset[int(start + rng.integers(dataset.episodes[episode]['length']))]


def get_vla_dataset(config):
    data = config.datasets.vla_data
    registry, = [item for item in (libero, robocasa) if data.data_mix in item.DATASET_NAMED_MIXTURES]
    stats, = read_json(Path(data.statistics)).values()
    if data.get('include_state', False):
        raise ValueError('The published benchmark mixtures use image and language observations only')
    components = registry.DATASET_NAMED_MIXTURES[data.data_mix]
    datasets = [EpisodeDataset(Path(data.data_root_dir) / name, registry, data, stats['action'], config.framework.action_model.action_horizon) for name, _, _ in components]
    return EpisodeMixture(datasets, [weight for _, weight, _ in components], config.seed)


def collate_fn(samples):
    return samples
