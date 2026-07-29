"""PyTorch Dataset/DataLoader over the unified processed schema (Section 3).

Shared by train_proposed.py, finetune_adversarial.py, and eval/evaluate.py so
every script sees the exact same tokenization/image preprocessing.
"""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class MultimodalFakeNewsDataset(Dataset):
    def __init__(self, processed_dir: str, split: str, tokenizer, max_text_len: int = 128, image_size: int = 224):
        self.processed_dir = Path(processed_dir)
        self.df = pd.read_parquet(self.processed_dir / f"{split}.parquet")
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        encoded = self.tokenizer(
            row["text"],
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )

        image_path = self.processed_dir / row["image_path"] if row["image_path"] else None
        if image_path is not None and image_path.exists():
            image = Image.open(image_path).convert("RGB")
        else:
            image = Image.new("RGB", (224, 224))  # blank placeholder for missing images
        pixel_values = self.image_transform(image)

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "pixel_values": pixel_values,
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "id": row["id"],
        }


def build_dataloader(
    processed_dir: str,
    split: str,
    tokenizer,
    batch_size: int,
    max_text_len: int = 128,
    image_size: int = 224,
    shuffle: bool | None = None,
    num_workers: int = 2,
) -> DataLoader:
    dataset = MultimodalFakeNewsDataset(processed_dir, split, tokenizer, max_text_len, image_size)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
