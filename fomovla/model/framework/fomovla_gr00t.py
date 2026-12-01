from fomovla.model.modules.action_model.gr00t_action_head import get_action_model
from fomovla.model.tools import FRAMEWORK_REGISTRY
from .base_framework import BasePolicyFramework


@FRAMEWORK_REGISTRY.register('FoMoVLAGR00T')
class FoMoVLAGR00T(BasePolicyFramework):
    def _init_action_head(self, text):
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = text.hidden_size
        self.action_model = get_action_model(self.config)

    def _action_features(self, hidden, ids):
        return hidden[-1]
