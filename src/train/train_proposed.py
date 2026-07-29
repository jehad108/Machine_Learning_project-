"""Phase 3 - proposed cross-modal attention model training.

Built around the Kaggle 2xT4 budget in implementation.md Section 2.1:
fp16 mixed precision, gradient accumulation, optional gradient checkpointing,
and per-epoch checkpointing + --resume so a killed 12h session can continue.

Usage:
    python -m src.train.train_proposed --config configs/proposed.yaml
    python -m src.train.train_proposed --config configs/proposed.yaml --resume_from_checkpoint experiments/proposed_cross_attention_v1/last.pt
"""
import argparse

import torch
from sklearn.metrics import f1_score
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.data.dataset import build_dataloader
from src.models.classifier import CrossModalFakeNewsClassifier
from src.models.text_encoder import load_tokenizer
from src.utils.config import load_config, prepare_run_dir, resolve_path, save_metrics, set_seed
from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_split(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["pixel_values"].to(device),
            )
            preds = logits.argmax(dim=-1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(batch["label"].tolist())
    return f1_score(all_labels, all_preds, average="macro")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume_from_checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run_dir = prepare_run_dir(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = load_tokenizer(cfg["model"]["text_encoder"]["name"])
    train_loader = build_dataloader(
        cfg["data"]["processed_dir"], "train", tokenizer,
        cfg["train"]["batch_size"], cfg["data"]["max_text_len"], cfg["data"]["image_size"],
    )
    val_loader = build_dataloader(
        cfg["data"]["processed_dir"], "val", tokenizer,
        cfg["train"]["batch_size"], cfg["data"]["max_text_len"], cfg["data"]["image_size"], shuffle=False,
    )

    model = CrossModalFakeNewsClassifier(cfg["model"]).to(device)
    if cfg["train"].get("gradient_checkpointing"):
        model.text_encoder.enable_gradient_checkpointing()
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)  # 2xT4 data parallelism, see Section 2.1

    optimizer = AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    total_steps = (len(train_loader) // cfg["train"]["grad_accum_steps"]) * cfg["train"]["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * cfg["train"]["warmup_ratio"]), num_training_steps=total_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"]["fp16"])
    criterion = torch.nn.CrossEntropyLoss()

    start_epoch = 0
    best_val_f1 = -1.0
    epochs_without_improvement = 0

    if args.resume_from_checkpoint:
        ckpt = torch.load(args.resume_from_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_f1 = ckpt.get("best_val_f1", -1.0)
        logger.info("resumed from %s at epoch %d", args.resume_from_checkpoint, start_epoch)

    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(tqdm(train_loader, desc=f"epoch {epoch}")):
            with torch.cuda.amp.autocast(enabled=cfg["train"]["fp16"]):
                logits = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["pixel_values"].to(device),
                )
                loss = criterion(logits, batch["label"].to(device)) / cfg["train"]["grad_accum_steps"]

            scaler.scale(loss).backward()
            running_loss += loss.item()

            if (step + 1) % cfg["train"]["grad_accum_steps"] == 0:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        val_f1 = evaluate_split(model, val_loader, device)
        logger.info("epoch %d | train_loss=%.4f | val_macro_f1=%.4f", epoch, running_loss / len(train_loader), val_f1)

        # Always save the latest checkpoint so a killed Kaggle session can resume (Section 2.1).
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_f1": best_val_f1,
            },
            resolve_path(cfg["output_dir"]) / "last.pt",
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), run_dir / "best_model.pt")
            logger.info("new best model (val_macro_f1=%.4f)", best_val_f1)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg["train"]["early_stopping_patience"]:
                logger.info("early stopping at epoch %d", epoch)
                break

    save_metrics(run_dir, {"best_val_macro_f1": best_val_f1})


if __name__ == "__main__":
    main()
