"""BanglaBERT wrapper (implementation.md Section 5 / 9.2, Bhattacharjee et al. 2022)."""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


def load_tokenizer(name: str = "csebuetnlp/banglabert"):
    return AutoTokenizer.from_pretrained(name)


class BanglaTextEncoder(nn.Module):
    def __init__(self, name: str = "csebuetnlp/banglabert", freeze_lower_n_layers: int = 0):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name)
        self.hidden_size = self.backbone.config.hidden_size
        self._freeze_lower_layers(freeze_lower_n_layers)

    def _freeze_lower_layers(self, n: int) -> None:
        """Freeze embeddings + the bottom n encoder layers -- a Kaggle T4 memory
        lever from implementation.md Section 2.1, not just a training choice."""
        if n <= 0:
            return
        for param in self.backbone.embeddings.parameters():
            param.requires_grad = False
        layers = self.backbone.encoder.layer
        for layer in layers[: min(n, len(layers))]:
            for param in layer.parameters():
                param.requires_grad = False

    def enable_gradient_checkpointing(self) -> None:
        self.backbone.gradient_checkpointing_enable()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state  # (batch, seq_len, hidden_size)
