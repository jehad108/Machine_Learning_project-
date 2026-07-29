"""Bidirectional cross-modal attention fusion (implementation.md Section 5,
following the MCAN co-attention precedent in Section 9.2: text queries image
and image queries text, rather than plain feature concatenation)."""
import torch
import torch.nn as nn


class CrossModalAttentionFusion(nn.Module):
    def __init__(self, text_dim: int, image_dim: int, d_model: int = 256, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, d_model)
        self.image_proj = nn.Linear(image_dim, d_model)

        self.text_to_image_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.image_to_text_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.text_norm = nn.LayerNorm(d_model)
        self.image_norm = nn.LayerNorm(d_model)

    def forward(self, text_tokens: torch.Tensor, image_regions: torch.Tensor):
        """
        text_tokens:   (batch, seq_len, text_dim)
        image_regions: (batch, num_regions, image_dim)
        Returns pooled (batch, d_model) representations for each direction.
        """
        t = self.text_proj(text_tokens)
        v = self.image_proj(image_regions)

        # Text queries image: image-grounded text representation.
        text_grounded, _ = self.text_to_image_attn(query=t, key=v, value=v)
        text_grounded = self.text_norm(text_grounded + t)

        # Image queries text: text-grounded image representation.
        image_grounded, _ = self.image_to_text_attn(query=v, key=t, value=t)
        image_grounded = self.image_norm(image_grounded + v)

        pooled_text = text_grounded.mean(dim=1)
        pooled_image = image_grounded.mean(dim=1)
        return pooled_text, pooled_image
