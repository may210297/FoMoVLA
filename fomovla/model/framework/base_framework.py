import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torch import nn

from fomovla.model.modules.vlm.qwen3_vl import Qwen3VLInterface
from fomovla.model.tools import FRAMEWORK_REGISTRY
from .share_tools import append_state, load_weights
from .spatiotemporal_mixin import AUXILIARY_PREFIXES, SpatiotemporalMixin, select_tokens


def build_framework(cfg, inference_only=False, **kwargs):
    return FRAMEWORK_REGISTRY[cfg.framework.name](cfg, inference_only=inference_only, **kwargs)


class BasePolicyFramework(SpatiotemporalMixin, nn.Module):
    state_in_prompt = False

    def __init__(self, config, inference_only=False):
        super().__init__()
        self.config = config
        self.action_horizon = config.framework.action_model.action_horizon
        self.qwen_vl_interface = Qwen3VLInterface(config)
        self._init_action_head(self.qwen_vl_interface.model.config.text_config)
        self._init_spatiotemporal(inference_only)

    @classmethod
    def from_pretrained(cls, pretrained_checkpoint: str, inference_only: bool = True, **kwargs):
        path = Path(pretrained_checkpoint)
        if path.is_dir():
            path = path / 'model.pt'
        folder = path.parent.parent if path.parent.name == 'checkpoints' else path.parent
        model_config = OmegaConf.load(folder / 'config.yaml')
        model = build_framework(cfg=model_config, inference_only=inference_only, **kwargs)
        model_state_dict = load_weights(path)
        if inference_only:
            model_state_dict = {key: value for key, value in model_state_dict.items() if not key.startswith(AUXILIARY_PREFIXES)}
        model.load_state_dict(model_state_dict, strict=True)
        if not inference_only:
            model.sync_ema_from_student()
        stats = folder / 'dataset_statistics.json'
        if stats.is_file():
            model.norm_stats = json.loads(stats.read_text(encoding='utf-8'))
        return model.eval() if inference_only else model

    def _suffix(self):
        cfg = self.config.framework.foresight
        return cfg.token * cfg.num_tokens

    def _encode(self, examples):
        images = [[view if isinstance(view, Image.Image) else Image.fromarray(view) for view in sample['image']] for sample in examples]
        instructions = [sample['lang'] for sample in examples]
        if any('state' in sample for sample in examples):
            states = [sample['state'] for sample in examples]
            if self.state_in_prompt:
                instructions = append_state(instructions, states)
                state = None
            else:
                state = torch.as_tensor(np.stack(states), device=next(self.parameters()).device).float()
        else:
            state = None
        inputs = self.qwen_vl_interface.build_qwenvl_inputs(images, instructions, [self._suffix()] * len(images))
        return self.qwen_vl_interface(**inputs).hidden_states, inputs.input_ids, state

    def _policy_loss(self, features, state, actions):
        repeats = self.config.framework.action_model.repeated_diffusion_steps
        def repeat(tensor):
            return tensor.repeat(repeats, 1, 1)
        features = [repeat(tensor) for tensor in features] if isinstance(features, list) else repeat(features)
        return self.action_model(features, repeat(actions), None if state is None else repeat(state))

    def forward(self, examples=None, *, vlm_batch=None):
        if not hasattr(self, 'foresight_decoder'):
            raise RuntimeError('Training requires inference_only=False')
        device = next(self.parameters()).device
        with torch.autocast(device.type, dtype=torch.bfloat16):
            if vlm_batch is not None:
                if examples is not None:
                    raise ValueError('Specify either a VLA or a VLM batch')
                loss = self.qwen_vl_interface.model(**vlm_batch).loss
                zero = sum(param.float().sum() * 0 for name, param in self.named_parameters() if not name.startswith('qwen_vl_interface.') and param.requires_grad)
                return {'action_loss': loss + zero}
            future = [s['foresight_image'] for s in examples]
            frames = [s['tracking_frames'] for s in examples]
            fallback = torch.tensor([s['foresight_image_fallback'] for s in examples], device=device, dtype=torch.bool)
            hidden, ids, state = self._encode(examples)
            features = self._action_features(hidden, ids)
            actions = torch.as_tensor(np.stack([s['action'] for s in examples]), device=device).float()[:, -self.action_horizon:]
            if actions.shape[1:] != (self.action_horizon, self.config.framework.action_model.action_dim):
                raise ValueError('Action target shape does not match policy horizon and width')
            policy = self._policy_loss(features, state, actions)
            cfg = self.config.framework
            foresight = self._compute_foresight_loss(hidden[-1], ids, future, fallback)
            queries = select_tokens(hidden[-1], ids, self.foresight_token_id, cfg.foresight.num_tokens)
            tracking = self._compute_point_tracking_loss(hidden, ids, frames, queries)
            total = policy + cfg.foresight.loss_weight * foresight + cfg.point_tracking.loss_weight * tracking
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite FoMoVLA training loss')
        return {'action_loss': total, 'policy_loss': policy, 'foresight_loss': foresight, 'tracking_loss': tracking}

    @torch.inference_mode()
    def predict_action(self, examples, **kwargs):
        with torch.autocast(next(self.parameters()).device.type, dtype=torch.bfloat16):
            hidden, ids, state = self._encode([examples] if isinstance(examples, dict) else examples)
            actions = self._predict(self._action_features(hidden, ids), state)
        return {'normalized_actions': actions.float().cpu().numpy()}

    def _predict(self, features, state):
        return self.action_model.predict_action(features, state)
