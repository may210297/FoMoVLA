from torch import nn
from fomovla.model.modules.action_model.layerwise_fm_action_head import get_action_model
from fomovla.model.tools import FRAMEWORK_REGISTRY
from .base_framework import BasePolicyFramework


@FRAMEWORK_REGISTRY.register('FoMoVLAPI')
class FoMoVLAPI(BasePolicyFramework):
    state_in_prompt = True

    def _init_action_head(self, text):
        settings = self.config.framework.action_model.diffusion_model_cfg
        width = settings.action_dit_hidden_dim
        if width % settings.attention_head_dim:
            raise ValueError('PI width must be divisible by head dimension')
        settings.num_layers = text.num_hidden_layers
        settings.input_embedding_dim = settings.cross_attention_dim = width
        settings.num_attention_heads = width // settings.attention_head_dim
        self.action_model = get_action_model(self.config)
        self.project_layers = nn.ModuleList(nn.Identity() if width == text.hidden_size else nn.Sequential(nn.LayerNorm(text.hidden_size), nn.Linear(text.hidden_size, width)) for _ in range(settings.num_layers))

    def _action_features(self, hidden, ids):
        return [project(tensor) for project, tensor in zip(self.project_layers, hidden[-len(self.project_layers):], strict=True)]
