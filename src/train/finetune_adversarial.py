"""Phase 5 - adversarial fine-tuning on BanFakeMM (implementation.md Section 4/9.3).

Loads the Phase 3 proposed-model checkpoint, freezes more of the text encoder,
and fine-tunes at a lower LR on the adversarial train split -- then Section 4's
evaluate.py measures recovery vs the pre-fine-tune generalization gap.

Usage:
    python -m src.train.finetune_adversarial --config configs/finetune.yaml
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--base_model_config", default="configs/proposed.yaml",
                         help="config the init_checkpoint was trained with, needed to rebuild the architecture")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_cfg = load_config(args.base_model_config)
    set_seed(cfg["seed"])
    run_dir = prepare_run_dir(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = load_tokenizer(base_cfg["model"]["text_encoder"]["name"])
    train_loader = build_dataloader(
        cfg["data"]["processed_dir"], "train", tokenizer,
        cfg["train"]["batch_size"], cfg["data"]["max_text_len"], cfg["data"]["image_size"],
    )
    val_loader = build_dataloader(
        cfg["data"]["processed_dir"], "val", tokenizer,
        cfg["train"]["batch_size"], cfg["data"]["max_text_len"], cfg["data"]["image_size"], shuffle=False,
    )

    model = CrossModalFakeNewsClassifier(base_cfg["model"]).to(device)
    state_dict = torch.load(resolve_path(cfg["init_checkpoint"]), map_location=device)
    model.load_state_dict(state_dict)
    logger.info("loaded initial checkpoint from %s", cfg["init_checkpoint"])

    model.text_encoder._freeze_lower_layers(cfg["train"]["freeze_lower_n_layers"])

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"],
    )
    total_steps = (len(train_loader) // cfg["train"]["grad_accum_steps"]) * cfg["train"]["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * cfg["train"]["warmup_ratio"]), num_training_steps=total_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"]["fp16"])
    criterion = torch.nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(tqdm(train_loader, desc=f"finetune epoch {epoch}")):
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

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["pixel_values"].to(device),
                )
                all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                all_labels.extend(batch["label"].tolist())
        val_f1 = f1_score(all_labels, all_preds, average="macro")
        logger.info("epoch %d | train_loss=%.4f | val_macro_f1=%.4f", epoch, running_loss / len(train_loader), val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), run_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg["train"]["early_stopping_patience"]:
                logger.info("early stopping at epoch %d", epoch)
                break

    save_metrics(run_dir, {"best_val_macro_f1": best_val_f1})


if __name__ == "__main__":
    main()
