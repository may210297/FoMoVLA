import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fomovla.model.modules.foresight_motion import (
    ForesightMAEDecoder, FutureConditionedCrossAttention, PointTrackProjector, PointVisibilityHead,
)


AUXILIARY_PREFIXES = ('foresight_decoder.', 'fcca.', 'track_projector.', 'visibility_head.')


def select_tokens(hidden, ids, token, count):
    mask = ids.eq(token)
    if not mask.sum(1).eq(count).all():
        raise ValueError(f'Expected {count} occurrences of token {token} in every example')
    return hidden[mask].reshape(ids.size(0), count, hidden.size(-1))


def trajectory_smoothness(displacement, visibility):
    if displacement.shape[:-1] != visibility.shape or displacement.shape[-2] < 3:
        raise ValueError('Expected matching tracks and visibility for at least three frames')
    acceleration = displacement.float().diff(n=2, dim=2)
    valid = (visibility[:, :, 2:] > 0.5).unsqueeze(-1).expand_as(acceleration)
    return (acceleration.square() * valid).sum() / valid.sum().clamp_min(1)


class SpatiotemporalMixin:
    def _init_spatiotemporal(self, inference_only):
        cfg = self.config.framework
        foresight = cfg.foresight
        tokenizer = self.qwen_vl_interface.processor.tokenizer
        backbone = self.qwen_vl_interface.model
        tokenizer.add_special_tokens({'additional_special_tokens': [foresight.token]}, replace_additional_special_tokens=False)
        if len(tokenizer) > backbone.get_input_embeddings().num_embeddings:
            backbone.resize_token_embeddings(len(tokenizer))
        self.foresight_token_id = tokenizer.get_vocab()[foresight.token]
        self.qwen_vl_interface.foresight_token_id = self.foresight_token_id
        with torch.no_grad():
            weights = backbone.get_input_embeddings().weight
            weights[self.foresight_token_id].copy_(weights[tokenizer.get_vocab()['<<']])
        if inference_only:
            return
        dim = backbone.config.text_config.hidden_size
        self.foresight_decoder = ForesightMAEDecoder(dim, foresight.decoder_dim, foresight.num_tokens, foresight.decoder_num_output, foresight.decoder_num_heads, foresight.decoder_num_blocks)
        self.fcca = FutureConditionedCrossAttention(dim, **cfg.fcca)
        self.track_projector = PointTrackProjector(dim, num_frames=self.action_horizon + 1)
        self.visibility_head = PointVisibilityHead(dim, num_frames=self.action_horizon + 1)
        object.__setattr__(self, '_visual_ema', copy.deepcopy(backbone.model.visual).requires_grad_(False).eval())

    @torch.no_grad()
    def sync_ema_from_student(self):
        self._visual_ema.load_state_dict(self.qwen_vl_interface.model.model.visual.state_dict(), strict=True)

    @torch.no_grad()
    def update_ema(self):
        student = self.qwen_vl_interface.model.model.visual
        self._visual_ema.to(next(student.parameters()).device)
        for teacher, online in zip(self._visual_ema.parameters(), student.parameters(), strict=True):
            if hasattr(online, 'ds_id'):
                import deepspeed
                with deepspeed.zero.GatheredParameters([online]):
                    teacher.lerp_(online.to(teacher.dtype), 1 - self.config.framework.foresight.ema_momentum)
            else:
                teacher.lerp_(online.to(teacher.dtype), 1 - self.config.framework.foresight.ema_momentum)
        for teacher, online in zip(self._visual_ema.buffers(), student.buffers(), strict=True):
            teacher.copy_(online)

    def _get_cotracker_model(self):
        if not hasattr(self, '_visual_ema'):
            raise RuntimeError('Tracking teacher is unavailable on an inference-only policy')
        if not hasattr(self, '_cotracker_model'):
            cfg = self.config.framework.point_tracking
            checkpoint, source = Path(cfg.cotracker_checkpoint), Path(cfg.cotracker_src_path)
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            if not source.is_dir():
                raise FileNotFoundError(source)
            sys.path.insert(0, str(source.resolve()))
            try:
                from cotracker.models.build_cotracker import build_cotracker
            finally:
                sys.path.pop(0)
            tracker = build_cotracker(checkpoint=str(checkpoint), offline=True, window_len=cfg.window_len)
            object.__setattr__(self, '_cotracker_model', tracker.eval().requires_grad_(False))
        return self._cotracker_model.to(next(self.parameters()).device)

    @torch.no_grad()
    def _future_targets(self, images, device):
        cfg = self.config.framework
        side = cfg.foresight.target_image_size
        processor = self.qwen_vl_interface.processor.image_processor
        inputs = processor(images=[views[0].resize((side, side)) for views in images], return_tensors='pt').to(device)
        grid = inputs.image_grid_thw
        if not grid.eq(grid[0]).all() or grid[0, 0] != 1:
            raise ValueError('Future images must have the same spatial grid')
        height, width = (grid[0, 1:] // processor.merge_size).tolist()
        with torch.autocast(device.type, dtype=torch.bfloat16):
            features, _ = self._visual_ema.to(device)(inputs.pixel_values.to(torch.bfloat16), grid_thw=grid)
        spatial = features.reshape(len(images), height, width, -1).permute(0, 3, 1, 2)
        return F.adaptive_avg_pool2d(spatial.float(), (cfg.point_tracking.grid_size,) * 2).flatten(2).transpose(1, 2)

    def _compute_foresight_loss(self, last_hidden, input_ids, foresight_images, fallback_mask):
        cfg = self.config.framework.foresight
        features = select_tokens(last_hidden, input_ids, self.foresight_token_id, cfg.num_tokens)
        valid = ~fallback_mask
        if not valid.any():
            return sum(0.0 * parameter.sum() for parameter in self.foresight_decoder.parameters() if parameter.requires_grad)
        predicted = self.foresight_decoder(features)
        target = self._future_targets([views for views, keep in zip(foresight_images, valid.tolist(), strict=True) if keep], predicted.device)
        return (1 - F.cosine_similarity(predicted[valid].float(), target, dim=-1)).mean()

    def _predict_tracks(self, hidden_states, input_ids, foresight_features):
        cfg = self.config.framework.point_tracking
        count = cfg.grid_size ** 2
        image_id = self.qwen_vl_interface.model.config.image_token_id
        primary = torch.stack([row[ids.eq(image_id)][:count] for row, ids in zip(hidden_states[cfg.align_layer], input_ids, strict=True)])
        if primary.shape[1] != count:
            raise ValueError('Missing primary-camera patch tokens')
        conditioned = self.fcca(primary, foresight_features)
        return self.track_projector(conditioned), self.visibility_head(conditioned)

    @torch.no_grad()
    def _tracking_targets(self, tracking_frames, device):
        tracker = self._get_cotracker_model()
        grid = self.config.framework.point_tracking.grid_size
        side = grid * 28
        frames = np.stack([[np.asarray(image.convert('RGB').resize((side, side))) for image in sample] for sample in tracking_frames])
        if frames.shape[1] != self.action_horizon + 1:
            raise ValueError('Tracking clip must cover the action horizon plus the current frame')
        video = torch.from_numpy(frames).to(device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3)
        height, width = tracker.model_resolution
        axis = torch.arange(grid, device=device) * 28 + 13.5
        rows, cols = torch.meshgrid(axis, axis, indexing='ij')
        centers = torch.stack((cols.flatten(), rows.flatten()), -1)
        scale = centers.new_tensor([width - 1, height - 1]) / (side - 1)
        query = F.pad(centers * scale, (1, 0)).expand(len(frames), -1, -1).contiguous()
        video = F.interpolate(video.flatten(0, 1), (height, width), mode='bilinear', align_corners=True).unflatten(0, frames.shape[:2])
        with torch.autocast(device.type, enabled=False):
            points, visibility, *_ = tracker(video=video, queries=query, iters=6)
        displacement = (points - points[:, :1]) / scale / side
        targets = displacement.transpose(1, 2), visibility.float().transpose(1, 2)
        if not torch.isfinite(targets[0]).all() or not ((targets[1] >= 0) & (targets[1] <= 1)).all():
            raise ValueError('Invalid CoTracker teacher targets')
        return targets

    def _compute_point_tracking_loss(self, hidden_states, input_ids, tracking_frames, foresight_features):
        predicted, logits = self._predict_tracks(hidden_states, input_ids, foresight_features)
        target, visibility = self._tracking_targets(tracking_frames, predicted.device)
        if predicted.shape != target.shape or logits.shape != visibility.shape:
            raise ValueError('Teacher and student trajectories must have identical shapes')
        return (F.mse_loss(predicted.float(), target) + F.binary_cross_entropy_with_logits(logits.float(), visibility)
                + self.config.framework.point_tracking.smooth_loss_weight * trajectory_smoothness(predicted, visibility))
