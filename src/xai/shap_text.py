"""Phase 6 - SHAP text explanations (implementation.md Section 4/9.4).

Uses SHAP's Partition explainer on a small, restricted case-study subset
rather than the full test set or KernelExplainer -- SHAP is flagged in
Section 2.1 as the most compute-heavy XAI step under the Kaggle budget.

Usage:
    python -m src.xai.shap_text --model_config configs/proposed.yaml \
        --checkpoint experiments/proposed_cross_attention_v1/best_model.pt \
        --processed_dir data/processed/banfakemm --split test \
        --n_cases 20 --output_dir reports/xai/shap_text
"""
import argparse
from pathlib import Path

import pandas as pd
import shap
import torch
import torch.nn.functional as F

from src.models.classifier import CrossModalFakeNewsClassifier
from src.models.text_encoder import load_tokenizer
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

logger = get_logger(__name__)


class TextOnlyPredictWrapper:
    """Freezes the image branch to a fixed blank image so SHAP can perturb
    only the text input and attribute predictions to tokens -- image
    attribution is Grad-CAM's job (gradcam_image.py), not SHAP's here."""

    def __init__(self, model, tokenizer, blank_pixel_values, max_text_len, device):
        self.model = model
        self.tokenizer = tokenizer
        self.blank_pixel_values = blank_pixel_values
        self.max_text_len = max_text_len
        self.device = device

    def __call__(self, texts):
        encoded = self.tokenizer(
            list(texts), padding="max_length", truncation=True,
            max_length=self.max_text_len, return_tensors="pt",
        )
        batch_size = len(texts)
        pixel_values = self.blank_pixel_values.expand(batch_size, -1, -1, -1).to(self.device)
        with torch.no_grad():
            logits = self.model(
                encoded["input_ids"].to(self.device),
                encoded["attention_mask"].to(self.device),
                pixel_values,
            )
        return F.softmax(logits, dim=-1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--processed_dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--n_cases", type=int, default=20)
    parser.add_argument("--output_dir", default="reports/xai/shap_text")
    args = parser.parse_args()

    cfg = load_config(args.model_config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = load_tokenizer(cfg["model"]["text_encoder"]["name"])
    model = CrossModalFakeNewsClassifier(cfg["model"]).to(device)
    model.load_state_dict(torch.load(resolve_path(args.checkpoint), map_location=device))
    model.eval()

    df = pd.read_parquet(resolve_path(args.processed_dir) / f"{args.split}.parquet")
    case_df = df.sample(n=min(args.n_cases, len(df)), random_state=42)

    blank_pixel_values = torch.zeros(1, 3, cfg["data"]["image_size"], cfg["data"]["image_size"])
    predict_fn = TextOnlyPredictWrapper(model, tokenizer, blank_pixel_values, cfg["data"]["max_text_len"], device)

    masker = shap.maskers.Text(tokenizer=lambda s: s.split())
    explainer = shap.Explainer(predict_fn, masker)

    logger.info("computing SHAP values for %d case-study rows", len(case_df))
    shap_values = explainer(case_df["text"].tolist())

    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, row_id in enumerate(case_df["id"]):
        html = shap.plots.text(shap_values[i], display=False)
        with open(out_dir / f"{row_id}.html", "w", encoding="utf-8") as f:
            f.write(html)

    logger.info("wrote %d SHAP explanations to %s", len(case_df), out_dir)


if __name__ == "__main__":
    main()
