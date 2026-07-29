"""Phase 6 - Grad-CAM image explanations (implementation.md Section 4/5/9.4,
Selvaraju et al. 2017), hooked on ResNetVisionEncoder.last_conv_layer.

Usage:
    python -m src.xai.gradcam_image --model_config configs/proposed.yaml \
        --checkpoint experiments/proposed_cross_attention_v1/best_model.pt \
        --processed_dir data/processed/banfakemm --split test \
        --n_cases 20 --output_dir reports/xai/gradcam
"""
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

from src.models.classifier import CrossModalFakeNewsClassifier
from src.models.text_encoder import load_tokenizer
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

logger = get_logger(__name__)


class TextConditionedVisionWrapper(torch.nn.Module):
    """Grad-CAM expects a model(image) -> logits signature. Freezes a fixed
    text input (empty prompt or the row's own headline) so gradients w.r.t.
    pixel_values flow purely through the vision branch + fusion head."""

    def __init__(self, model, input_ids, attention_mask):
        super().__init__()
        self.model = model
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def forward(self, pixel_values):
        batch_size = pixel_values.shape[0]
        input_ids = self.input_ids.expand(batch_size, -1)
        attention_mask = self.attention_mask.expand(batch_size, -1)
        return self.model(input_ids, attention_mask, pixel_values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--processed_dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--n_cases", type=int, default=20)
    parser.add_argument("--output_dir", default="reports/xai/gradcam")
    args = parser.parse_args()

    cfg = load_config(args.model_config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = load_tokenizer(cfg["model"]["text_encoder"]["name"])
    model = CrossModalFakeNewsClassifier(cfg["model"]).to(device)
    model.load_state_dict(torch.load(resolve_path(args.checkpoint), map_location=device))
    model.eval()

    processed_dir = resolve_path(args.processed_dir)
    df = pd.read_parquet(processed_dir / f"{args.split}.parquet")
    case_df = df[df["image_path"] != ""].sample(n=min(args.n_cases, len(df)), random_state=42)

    image_transform = transforms.Compose(
        [
            transforms.Resize((cfg["data"]["image_size"], cfg["data"]["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for _, row in case_df.iterrows():
        encoded = tokenizer(
            row["text"], padding="max_length", truncation=True,
            max_length=cfg["data"]["max_text_len"], return_tensors="pt",
        )
        wrapped_model = TextConditionedVisionWrapper(
            model, encoded["input_ids"].to(device), encoded["attention_mask"].to(device)
        )

        image_path = processed_dir / row["image_path"]
        pil_image = Image.open(image_path).convert("RGB")
        input_tensor = image_transform(pil_image).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_class = int(model(
                encoded["input_ids"].to(device), encoded["attention_mask"].to(device), input_tensor
            ).argmax(dim=-1))

        cam = GradCAM(model=wrapped_model, target_layers=[model.vision_encoder.last_conv_layer])
        grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_class)])[0]

        rgb_img = np.array(pil_image.resize((cfg["data"]["image_size"], cfg["data"]["image_size"]))) / 255.0
        overlay = show_cam_on_image(rgb_img.astype(np.float32), grayscale_cam, use_rgb=True)
        Image.fromarray(overlay).save(out_dir / f"{row['id']}_pred{pred_class}.png")

    logger.info("wrote %d Grad-CAM overlays to %s", len(case_df), out_dir)


if __name__ == "__main__":
    main()
