# Architecture Blueprint — Cross-Modal Attention Model

Implemented in [src/models/](../src/models/); design rationale from [implementation.md](../implementation.md) Section 5.

## Text Encoder
`csebuetnlp/banglabert` (BanglaBERT) via `transformers.AutoModel`, wrapped in [`src/models/text_encoder.py`](../src/models/text_encoder.py). Outputs per-token embeddings `T ∈ R^(seq_len × hidden_size)`. Supports freezing the bottom N layers (Kaggle T4 memory lever) and gradient checkpointing.

## Vision Encoder
ResNet-50 (ImageNet-pretrained), wrapped in [`src/models/vision_encoder.py`](../src/models/vision_encoder.py). Chosen over ViT-B/16 as the first architecture because Grad-CAM needs a clean convolutional target layer (`layer4`); ViT would require attention-rollout instead (stretch goal, see implementation.md Section 8). Outputs spatial region embeddings `V ∈ R^(num_regions × 2048)` rather than a single pooled vector, so the fusion layer can attend over image regions.

## Fusion Mechanism
Implemented in [`src/models/fusion.py`](../src/models/fusion.py) as bidirectional cross-modal attention, following the MCAN co-attention precedent:

- **Text → Image**: text tokens as queries, image regions as keys/values (`nn.MultiheadAttention`), producing an image-grounded text representation.
- **Image → Text**: image regions as queries, text tokens as keys/values, producing a text-grounded image representation.
- Both projected to a shared `d_model` (default 256) before attention, each residual-connected + layer-normed, then mean-pooled.
- The two pooled vectors are concatenated and passed through an MLP classification head (`src/models/classifier.py`) to a 2-class (real/fake) output.

This differs from simple feature concatenation (used by the classical baseline) precisely so the model can learn *which* image regions support or contradict *which* words — the mechanism Phase 6's Grad-CAM + SHAP case studies are meant to surface.

## Ablation-friendly design
Both encoders are swappable via `configs/proposed.yaml`; the classical baseline (`src/models/classical_baseline.py`) reuses the same processed data and TF-IDF/pooled-CNN features so Phase 4's generalization-gap comparison is apples-to-apples.
