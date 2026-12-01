# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025].
# Modification: [rm and add some connect adapter to match with fomovla, e.g., "rm "].
# Action repeat is inspired by CogACT




import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta

from transformers.feature_extraction_utils import BatchFeature

from fomovla.model.modules.action_model.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)
from fomovla.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT







class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError("Expected `timesteps` to have shape (B,) so we can replicate across T.")

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x








class FlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        full_config,
    ):
        super().__init__()
        config = full_config.framework.action_model
        self.full_config = full_config

        if config.action_model_type != 'DiT-B':
            raise ValueError('FoMoVLAGR00T requires the published DiT-B head')
        self.input_embedding_dim = 768
        diffusion_model_cfg = {'input_embedding_dim': 768, 'attention_head_dim': 64, 'num_attention_heads': 12, **config.diffusion_model_cfg}
        self.model = DiT(**diffusion_model_cfg)


        self.action_horizon = int(config.action_horizon)

        # ------------------------------------------------------------------
        # Action / state dimensions
        #   action_dim: DoF of the robot action (e.g. 7 for 6-DoF + gripper)
        #   state_dim:  proprioception dimension; set to 0/None to disable
        #               the state_encoder branch entirely.
        # ------------------------------------------------------------------
        self.action_dim = config.action_dim

        # ------------------------------------------------------------------
        # Inference denoising steps
        #   num_inference_timesteps: Euler steps during predict_action().
        #   Typically 4–10; fewer = faster but less accurate.
        # ------------------------------------------------------------------
        self.num_inference_timesteps = config.num_inference_timesteps

        # ------------------------------------------------------------------
        # hidden_size: intermediate MLP width for state_encoder / action_decoder.
        #   Decoupled from input_embedding_dim so you can use a smaller hidden
        #   for the MLP without changing the DiT latent size.
        # ------------------------------------------------------------------
        self.hidden_size = config.hidden_size

        self.state_encoder = (
            MLP(
                input_dim=config.state_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.input_embedding_dim,
            )
            if config.state_dim
            else None
        )

        self.action_encoder = ActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = MLP(
            input_dim=self.model.config.output_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        # ------------------------------------------------------------------
        # future_tokens: learnable query tokens prepended before the action
        #   sequence so the DiT has dedicated "planning" slots.
        #   num_target_vision_tokens controls how many such tokens are added.
        # ------------------------------------------------------------------
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        # ------------------------------------------------------------------
        # Positional embedding over the action sequence
        #   add_pos_embed: whether to add sinusoidal-style learned PE
        #   max_seq_len:   max supported action sequence length
        # ------------------------------------------------------------------
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # ------------------------------------------------------------------
        # Flow-matching noise schedule (Beta distribution)
        #   noise_beta_alpha / noise_beta_beta: Beta(α, β) shape params.
        #   noise_s: upper-clip of the sampled value so t ∈ [0, noise_s].
        #   num_timestep_buckets: discretise continuous t into N buckets for
        #     the timestep encoder inside DiT.
        # ------------------------------------------------------------------
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=self.config.noise_s)
        return self.config.noise_s * (1 - sample)

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def forward(
        self, vl_embs: torch.Tensor, actions: torch.Tensor, state: torch.Tensor = None,
        encoder_attention_mask=None, action_prior=None, alpha=0.5,
    ):
        """
        vl_embs: shape (B, seq_length, feature_dim)
        actions: shape (B, action_horizon, action_dim)
        action_prior: optional [B, action_horizon, action_dim] VLM-predicted action prior (in normalized action space [-1,1])
        alpha: mixing weight for action_prior; controls how much prior replaces noise at t=0
        """
        device = vl_embs.device

        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)

        # Inject action prior: replace part of the noise with the prior signal.
        # The prior lives in action space [-1,1], same as `actions`.
        # We blend it linearly: noise_init = alpha * prior + (1-alpha) * noise
        # This shifts the starting distribution toward the prior while retaining stochasticity.
        # Note: this changes the effective noise level at t=0, which the model learns to handle
        # since training and inference use the same formula.
        if action_prior is not None:
            noise_init = alpha * action_prior + (1.0 - alpha) * noise
        else:
            noise_init = noise

        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise_init + t * actions
        velocity = actions - noise_init

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized)

        # embed state
        state_features = self.state_encoder(state) if state is not None else None

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        sa_embs = (
            torch.cat((state_features, future_tokens, action_features), dim=1)
            if state_features is not None
            else torch.cat((future_tokens, action_features), dim=1)
        )

        # Join VLM features with state and action embedding along sequence dimension.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        )
        pred = self.action_decoder(model_output)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        loss = ((pred_actions - velocity) ** 2).mean()
        return loss

    @torch.no_grad()
    def predict_action(self, vl_embs: torch.Tensor, state: torch.Tensor = None,
                       action_prior=None, alpha=0.5) -> torch.Tensor:
        # Set initial actions as the sampled noise, optionally mixed with action prior.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        pure_noise = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )
        if action_prior is not None:
            actions = alpha * action_prior + (1.0 - alpha) * pure_noise
        else:
            actions = pure_noise

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        state_features = self.state_encoder(state) if state is not None else None

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(size=(batch_size,), fill_value=t_discretized, device=device)
            action_features = self.action_encoder(actions, timesteps_tensor)
            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            sa_embs = (
                torch.cat((state_features, future_tokens, action_features), dim=1)
                if state_features is not None
                else torch.cat((future_tokens, action_features), dim=1)
            )

            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.

    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return FlowmatchingActionHead(full_config=config)
