import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.collections import LineCollection
from omegaconf import OmegaConf

from fomovla.dataloader.lerobot_datasets import get_vla_dataset
from fomovla.model.framework import FoMoVLAGR00T
from fomovla.model.framework.share_tools import load_weights
from fomovla.model.framework.spatiotemporal_mixin import select_tokens


def joint_pca(target, predicted):
    features = torch.cat([target, predicted]).float().cpu()
    centered = features - features.mean(0)
    _, _, vectors = torch.linalg.svd(centered, full_matrices=False)
    colors = centered @ vectors[:3].T
    lower, upper = colors.amin(0), colors.amax(0)
    return ((colors - lower) / (upper - lower).clamp_min(1e-8)).reshape(2, 8, 8, 3).numpy()


def draw_tracks(axis, image, displacement, visibility):
    axis.imshow(image.resize((224, 224)))
    rows, cols = np.meshgrid(np.arange(8), np.arange(8), indexing='ij')
    centers = np.stack([cols, rows], -1).reshape(64, 1, 2) * 28 + 13.5
    points = centers + displacement.float().cpu().numpy() * 224
    visible = (visibility > 0.5).cpu().numpy()
    segments = np.stack([points[:, :-1], points[:, 1:]], axis=2)
    keep = visible[:, :-1] & visible[:, 1:]
    lines = LineCollection(segments[keep], cmap='viridis', linewidths=1.5, clim=(0, points.shape[1]-1))
    lines.set_array(np.broadcast_to(np.arange(points.shape[1]-1), keep.shape)[keep]); axis.add_collection(lines)
    axis.scatter(*points[visible[:, 0], 0].T, s=3, color='white')
    axis.set(xlim=(-0.5, 223.5), ylim=(223.5, -0.5))


@torch.inference_mode()
def main(benchmark):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--ema-checkpoint', type=Path, help='Exact vision teacher snapshot, if separately saved')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if cfg.framework.name != 'FoMoVLAGR00T' or cfg.datasets.vla_data.data_mix != {'libero': 'libero_all', 'robocasa': 'fourier_gr1_unified_1000'}[benchmark]:
        raise ValueError('Expected the benchmark-specific GR00T config')
    model = FoMoVLAGR00T(cfg, inference_only=False)
    model.load_state_dict(load_weights(args.checkpoint), strict=True)
    model.sync_ema_from_student()
    if args.ema_checkpoint:
        model._visual_ema.load_state_dict(load_weights(args.ema_checkpoint), strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    sample = get_vla_dataset(cfg)[args.index]
    if sample['foresight_image_fallback']:
        raise ValueError('Choose a frame with a distinct future target')
    current, future = sample['image'][0], sample['foresight_image'][0]
    with torch.autocast(device.type, dtype=torch.bfloat16):
        hidden, ids, _ = model._encode([sample])
        features = select_tokens(hidden[-1], ids, model.foresight_token_id, cfg.framework.foresight.num_tokens)
        pred = model.foresight_decoder(features)[0]
        tracks, logits = model._predict_tracks(hidden, ids, features)
        now, target = model._future_targets([[current], [future]], device)
    truth, visibility = model._tracking_targets([sample['tracking_frames']], device)
    gt, forecast = joint_pca(target, pred)
    change = (1 - F.cosine_similarity(pred.float(), now.float(), dim=-1)).reshape(8, 8).cpu()
    figure, axes = plt.subplots(1, 7, figsize=(16, 3.2), layout='constrained')
    for axis, title in zip(axes, ['Current frame', 'Future frame', 'Future features', 'Foresight features', 'Teacher tracks', 'Predicted tracks', 'Foresight change'], strict=True):
        axis.set_title(title, fontsize=10); axis.set_axis_off()
    for axis, image in zip(axes[:4], (current, future, gt, forecast), strict=True):
        axis.imshow(image)
    draw_tracks(axes[4], current, truth[0], visibility[0]); draw_tracks(axes[5], current, tracks[0], logits[0].sigmoid())
    heat = axes[6].imshow(change, cmap='magma', vmin=0, vmax=2)
    figure.colorbar(heat, ax=axes[6], shrink=0.6, label='1 − cosine')
    teacher = 'saved EMA' if args.ema_checkpoint else 'checkpoint vision encoder'
    figure.suptitle(f"{sample['lang']}  |  future target: {teacher}", fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300); plt.close(figure)
