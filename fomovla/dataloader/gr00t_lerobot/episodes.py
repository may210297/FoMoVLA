import json
from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as parquet
from torch.utils.data import Dataset


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def read_frames(path, times, fps):
    indices = [round(seconds * fps) for seconds in times]
    wanted = set(indices)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        first = max(0, int(min(times) / stream.time_base) - 1)
        container.seek(first, stream=stream, backward=True)
        images = {}
        for frame in container.decode(stream):
            index = round(frame.time * fps)
            if index in wanted:
                images[index] = frame.to_image().convert('RGB')
            if index >= max(wanted):
                break
    return [images[index] for index in indices]


class EpisodeDataset(Dataset):
    def __init__(self, root, registry, cfg, stats, horizon):
        self.root = Path(root)
        self.cfg, self.registry, self.horizon = cfg, registry, horizon
        self.info = read_json(self.root / 'meta/info.json')
        self.modality = read_json(self.root / 'meta/modality.json')
        self.episodes = read_json_lines(self.root / 'meta/episodes.jsonl')
        self.tasks = {row['task_index']: row['task'] for row in read_json_lines(self.root / 'meta/tasks.jsonl')}
        self.ends = list(accumulate(row['length'] for row in self.episodes))
        self.low = np.asarray(stats['min'], dtype=np.float32)
        self.high = np.asarray(stats['max'], dtype=np.float32)
        self.mask = np.asarray(stats['mask'], dtype=bool)
        if cfg.tracking_frame_count != horizon + 1 or not cfg.include_tracking_frames or not cfg.include_foresight_image:
            raise ValueError('FoMoVLA requires both targets and a tracking clip of horizon + 1 frames')

    def __len__(self):
        return self.ends[-1]

    def _path(self, template, episode, **kwargs):
        return self.root / self.info[template].format(episode_index=episode, episode_chunk=episode // self.info['chunks_size'], **kwargs)

    @lru_cache(maxsize=1)
    def _table(self, episode):
        return parquet.read_table(self._path('data_path', episode))

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        slot = bisect_right(self.ends, index)
        episode = self.episodes[slot]['episode_index']
        step = index - (self.ends[slot - 1] if slot else 0)
        table = self._table(episode)
        length = self.episodes[slot]['length']
        if len(table) != length:
            raise ValueError(f'Episode {episode} length differs from metadata')
        future = min(step + self.cfg.foresight_frame_offset, length - 1)
        indices = np.minimum(step + np.arange(self.horizon + 1), length - 1)
        views, next_views = [], []
        for camera_index, camera in enumerate(self.registry.VIDEO_KEYS):
            key = self.modality['video'][camera.removeprefix('video.')]['original_key']
            frame_ids = [step, future, *indices] if camera_index == 0 else [step, future]
            times = [table['timestamp'][int(i)].as_py() for i in frame_ids]
            images = read_frames(self._path('video_path', episode, video_key=key), times, self.info['fps'])
            views.append(images[0]); next_views.append(images[1])
            if camera_index == 0:
                tracks = images[2:]
        columns = []
        for action in self.registry.ACTION_KEYS:
            field = self.modality['action'][action.removeprefix('action.')]
            column = table[field.get('original_key', 'action')]
            values = np.stack([column[int(i)].as_py()[field['start']:field['end']] for i in indices[:-1]])
            if not field.get('absolute', True):
                values[step + np.arange(self.horizon) >= length] = 0
            columns.append(values)
        actions = np.concatenate(columns, axis=-1).astype(np.float32)
        if actions.shape != (self.horizon, self.low.size):
            raise ValueError(f'Action shape disagrees with saved statistics: {actions.shape}')
        valid = self.mask & (self.high != self.low)
        actions[:, valid] = (2 * (actions[:, valid] - self.low[valid]) / (self.high[valid] - self.low[valid]) - 1)
        actions[:, self.mask & ~valid] = 0
        annotation = self.modality['annotation'][self.registry.LANGUAGE_KEY.removeprefix('annotation.')]['original_key']
        return {'image': views, 'lang': self.tasks[table[annotation][step].as_py()], 'action': actions,
                'foresight_image': next_views, 'foresight_image_fallback': future == step, 'tracking_frames': tracks}
