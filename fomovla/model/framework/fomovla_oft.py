import torch.nn.functional as F
from .spatiotemporal_mixin import select_tokens
from fomovla.model.modules.action_model.mlp_action_head import get_action_model
from fomovla.model.tools import FRAMEWORK_REGISTRY
from .base_framework import BasePolicyFramework


@FRAMEWORK_REGISTRY.register('FoMoVLAOFT')
class FoMoVLAOFT(BasePolicyFramework):
    state_in_prompt = True

    def _init_action_head(self, text):
        self.config.framework.action_model.action_hidden_dim = text.hidden_size
        self.action_model = get_action_model(self.config)
        self.action_token = '🔍'
        self.action_token_id, = self.qwen_vl_interface.processor.tokenizer(self.action_token, add_special_tokens=False)['input_ids']

    def _suffix(self):
        return super()._suffix() + f' Please predict the next {self.action_horizon} robot actions: <action>{self.action_token * self.action_horizon}<action>.'

    def _action_features(self, hidden, ids):
        return select_tokens(hidden[-1], ids, self.action_token_id, self.action_horizon)

    def _predict(self, features, state):
        return self.action_model.predict_action(features)

    def _policy_loss(self, features, state, actions):
        return F.l1_loss(self._predict(features, state), actions)
