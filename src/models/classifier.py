"""Full model: text encoder + vision encoder + cross-modal fusion + head
(implementation.md Section 5). Encoders are swappable via config so ablations
(text-only, image-only) can reuse this same class and training loop."""
import torch
import torch.nn as nn

from src.models.fusion import CrossModalAttentionFusion
from src.models.text_encoder import BanglaTextEncoder
from src.models.vision_encoder import ResNetVisionEncoder


class CrossModalFakeNewsClassifier(nn.Module):
    def __init__(self, model_cfg: dict):
        super().__init__()
        text_cfg = model_cfg["text_encoder"]
        vision_cfg = model_cfg["vision_encoder"]
        d_model = model_cfg["d_model"]
        fusion_cfg = model_cfg["fusion"]
        clf_cfg = model_cfg["classifier"]

        self.text_encoder = BanglaTextEncoder(
            name=text_cfg["name"], freeze_lower_n_layers=text_cfg.get("freeze_lower_n_layers", 0)
        )
        self.vision_encoder = ResNetVisionEncoder(pretrained=vision_cfg.get("pretrained", True))

        self.fusion = CrossModalAttentionFusion(
            text_dim=self.text_encoder.hidden_size,
            image_dim=self.vision_encoder.out_channels,
            d_model=d_model,
            n_heads=fusion_cfg["n_heads"],
            dropout=fusion_cfg["dropout"],
        )

        self.head = nn.Sequential(
            nn.Linear(d_model * 2, clf_cfg["hidden_dim"]),
            nn.ReLU(),
            nn.Dropout(clf_cfg["dropout"]),
            nn.Linear(clf_cfg["hidden_dim"], clf_cfg["n_classes"]),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor):
        text_tokens = self.text_encoder(input_ids, attention_mask)
        image_regions = self.vision_encoder(pixel_values)
        pooled_text, pooled_image = self.fusion(text_tokens, image_regions)
        fused = torch.cat([pooled_text, pooled_image], dim=-1)
        return self.head(fused)  # (batch, n_classes) logits
