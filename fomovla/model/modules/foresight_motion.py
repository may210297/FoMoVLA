import numpy as np
import torch
from torch import nn
from timm.models.vision_transformer import Block


def _get_2d_sincos_pos_embed(embed_dim, grid_size):
    """Generate 2D sin-cos positional embedding."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, -1])

    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def _get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """Generate 1D sin-cos positional embedding from grid positions."""
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)


class ForesightMAEDecoder(nn.Module):
    """
    MAE-style decoder for future visual feature prediction.

    Expands N_query tokens to N_output tokens using learnable mask tokens,
    then decodes through ViT blocks. Avoids mode collapse by using cosine
    similarity loss (computed externally) instead of L1 regression.

    Architecture:
        Linear(vlm_dim, decoder_dim)  -> [B, N_query, decoder_dim]
        Concat mask tokens            -> [B, N_output, decoder_dim]
        + sin-cos positional embedding
        ViT Blocks (num_blocks)
        LayerNorm
        Linear(decoder_dim, vlm_dim)  -> [B, N_output, vlm_dim]
    """

    def __init__(
        self,
        vlm_dim: int = 2048,
        decoder_dim: int = 1024,
        num_query: int = 16,
        num_output: int = 64,
        num_heads: int = 16,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()

        self.vlm_dim = vlm_dim
        self.decoder_dim = decoder_dim
        self.num_query = num_query
        self.num_output = num_output
        self.num_mask_tokens = num_output - num_query

        # Project from VLM dim to decoder dim
        self.projector = nn.Linear(vlm_dim, decoder_dim)

        # Learnable mask tokens
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))

        # Fixed sin-cos positional embedding
        grid_size = int(num_output**0.5)
        assert grid_size * grid_size == num_output, (
            f"num_output={num_output} must be a perfect square"
        )
        pos_embed = _get_2d_sincos_pos_embed(decoder_dim, grid_size)
        self.pos_embed = nn.Parameter(
            torch.from_numpy(pos_embed).float().unsqueeze(0), requires_grad=False
        )

        # ViT decoder blocks
        self.decoder = nn.Sequential(
            *[
                Block(decoder_dim, num_heads=num_heads, mlp_ratio=4.0,
                      qkv_bias=True, norm_layer=nn.LayerNorm)
                for _ in range(num_blocks)
            ]
        )

        # Output projection
        self.norm = nn.LayerNorm(decoder_dim)
        self.pred = nn.Linear(decoder_dim, vlm_dim)

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.normal_(self.mask_token, std=0.02)
        # Xavier init for linear layers
        nn.init.xavier_uniform_(self.projector.weight)
        nn.init.zeros_(self.projector.bias)
        nn.init.xavier_uniform_(self.pred.weight)
        nn.init.zeros_(self.pred.bias)

    def forward(self, query_tokens: torch.Tensor) -> torch.Tensor:
        """
        Decode query tokens into full spatial feature predictions.

        Args:
            query_tokens: (B, N_query, vlm_dim) hidden states at <foresight> positions

        Returns:
            predicted_features: (B, N_output, vlm_dim) decoded feature predictions
        """
        if query_tokens.shape[1:] != (self.num_query, self.vlm_dim):
            raise ValueError(f"Unexpected foresight token shape: {query_tokens.shape}")
        B = query_tokens.shape[0]

        # Project to decoder dim
        x = self.projector(query_tokens)  # [B, N_query, decoder_dim]

        # Expand with mask tokens
        mask_tokens = self.mask_token.expand(B, self.num_mask_tokens, -1)
        x = torch.cat([x, mask_tokens], dim=1)  # [B, N_output, decoder_dim]

        # Add positional embedding
        x = x + self.pos_embed

        # Decode
        x = self.decoder(x)  # [B, N_output, decoder_dim]

        # Project back to vlm_dim
        x = self.norm(x)
        x = self.pred(x)  # [B, N_output, vlm_dim]

        return x


class FutureConditionedCrossAttention(nn.Module):
    """
    Enhances image features by cross-attending to foresight (goal) features.

    Pre-norm architecture with residual connection. Zero-initialized output
    projection ensures the module starts as identity (no disturbance to
    existing training).

    Args:
        embed_dim: Hidden dimension (must match VLM hidden size)
        num_heads: Number of attention heads
        num_layers: Number of cross-attention layers
    """

    def __init__(
        self,
        embed_dim: int = 2048,
        num_heads: int = 8,
        num_layers: int = 1,
    ) -> None:
        super().__init__()

        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm_q": nn.LayerNorm(embed_dim),
                        "norm_kv": nn.LayerNorm(embed_dim),
                        "cross_attn": nn.MultiheadAttention(
                            embed_dim=embed_dim,
                            num_heads=num_heads,
                            batch_first=True,
                        ),
                    }
                )
            )
        self._initialize_weights()

    def _initialize_weights(self):
        for layer in self.layers:
            # Zero-init output projection for stable start (identity at init)
            nn.init.zeros_(layer["cross_attn"].out_proj.weight)
            nn.init.zeros_(layer["cross_attn"].out_proj.bias)

    def forward(
        self,
        image_features: torch.Tensor,
        goal_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            image_features: (B, N_img, D) vision tokens from VLM hidden layer
            goal_features: (B, N_goal, D) foresight features (no detach)

        Returns:
            enhanced_features: (B, N_img, D) goal-conditioned image features
        """
        x = image_features
        for layer in self.layers:
            q = layer["norm_q"](x)
            kv = layer["norm_kv"](goal_features)
            attn_out, _ = layer["cross_attn"](q, kv, kv)
            x = x + attn_out
        return x


def _init_linear(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class PointTrackProjector(nn.Module):
    def __init__(self, vlm_dim=2048, hidden_dim=1024, num_frames=9):
        super().__init__()
        self.num_frames = num_frames
        self.vlm_norm = nn.LayerNorm(vlm_dim)
        self.fc1 = nn.Linear(vlm_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, num_frames * 2)
        self.apply(_init_linear)

    def forward(self, vision_tokens):
        return self.fc2(self.act(self.fc1(self.vlm_norm(vision_tokens)))).unflatten(-1, (self.num_frames, 2))


class PointVisibilityHead(nn.Module):
    def __init__(self, vlm_dim=2048, hidden_dim=512, num_frames=9):
        super().__init__()
        self.fc1 = nn.Linear(vlm_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, num_frames)
        self.apply(_init_linear)

    def forward(self, vision_tokens):
        return self.fc2(self.act(self.fc1(vision_tokens)))
