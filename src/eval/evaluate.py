"""Phase 4 - Generalization Gap Analysis, and re-used after Phase 5 to measure
recovery (implementation.md Section 4).

Evaluates a trained proposed-model checkpoint on both the in-domain
(MultiBanFakeDetect) test split and the adversarial (BanFakeMM) test split,
then reports the gap per pipeline.sty's definition:
    gap = metric_indomain - metric_adversarial

Usage:
    python -m src.eval.evaluate --model_config configs/proposed.yaml \
        --checkpoint experiments/proposed_cross_attention_v1/best_model.pt \
        --indomain_processed_dir data/processed/multibanfakedetect \
        --adversarial_processed_dir data/processed/banfakemm \
        --output_report reports/generalization_gap_report.json
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.dataset import build_dataloader
from src.eval.metrics import compute_classification_metrics, generalization_gap
from src.models.classifier import CrossModalFakeNewsClassifier
from src.models.text_encoder import load_tokenizer
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

logger = get_logger(__name__)


@torch.no_grad()
def run_inference(model, loader, device):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    for batch in loader:
        logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["pixel_values"].to(device),
        )
        probs = F.softmax(logits, dim=-1)[:, 1]  # P(fake)
        y_true.extend(batch["label"].tolist())
        y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
        y_prob.extend(probs.cpu().tolist())
    return y_true, y_pred, y_prob


def evaluate_on_processed_dir(model, tokenizer, processed_dir, cfg, device, split="test"):
    loader = build_dataloader(
        processed_dir, split, tokenizer,
        batch_size=cfg["train"]["batch_size"], max_text_len=cfg["data"]["max_text_len"],
        image_size=cfg["data"]["image_size"], shuffle=False,
    )
    y_true, y_pred, y_prob = run_inference(model, loader, device)
    return compute_classification_metrics(y_true, y_pred, y_prob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--indomain_processed_dir", required=True)
    parser.add_argument("--adversarial_processed_dir", required=True)
    parser.add_argument("--output_report", default="reports/generalization_gap_report.json")
    args = parser.parse_args()

    cfg = load_config(args.model_config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = load_tokenizer(cfg["model"]["text_encoder"]["name"])
    model = CrossModalFakeNewsClassifier(cfg["model"]).to(device)
    model.load_state_dict(torch.load(resolve_path(args.checkpoint), map_location=device))

    logger.info("evaluating on in-domain test split: %s", args.indomain_processed_dir)
    indomain_metrics = evaluate_on_processed_dir(model, tokenizer, args.indomain_processed_dir, cfg, device)

    logger.info("evaluating on adversarial test split: %s", args.adversarial_processed_dir)
    adversarial_metrics = evaluate_on_processed_dir(model, tokenizer, args.adversarial_processed_dir, cfg, device)

    gap = generalization_gap(indomain_metrics, adversarial_metrics)

    report = {
        "checkpoint": args.checkpoint,
        "indomain_metrics": indomain_metrics,
        "adversarial_metrics": adversarial_metrics,
        "generalization_gap": gap,
    }

    out_path = resolve_path(args.output_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("wrote generalization gap report to %s", out_path)
    logger.info("gap: %s", gap)


if __name__ == "__main__":
    main()
