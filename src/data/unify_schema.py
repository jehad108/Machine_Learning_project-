"""Phase 2 - Unified schema mapping + frozen split assignment.

Two responsibilities, run in this order:

1. `assign-splits`  - stratified train/val/test split, computed ONCE per raw
   source and frozen to disk, before noise injection touches anything
   (implementation.md Section 3: "no near-duplicate or augmented sample
   leaks across splits").
2. `unify`           - normalize text/images and map both sources onto the
   shared schema: id, text, image_path, label, source, is_noisy, split.

Usage:
    python -m src.data.unify_schema assign-splits --source multibanfakedetect
    python -m src.data.unify_schema unify --source multibanfakedetect \
        --input_csv data/interim/multibanfakedetect_noisy/metadata_noisy.csv
    python -m src.data.unify_schema unify --source banfakemm \
        --input_csv data/raw/banfakemm/metadata.csv
"""
import argparse
import unicodedata
from pathlib import Path

import cv2
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.utils.config import PROJECT_ROOT, set_seed
from src.utils.logging import get_logger

logger = get_logger(__name__)

SCHEMA_COLUMNS = ["id", "text", "image_path", "label", "source", "is_noisy", "split"]


def assign_splits(
    df: pd.DataFrame,
    label_col: str = "label",
    train_size: float = 0.7,
    val_size: float = 0.1,
    test_size: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6

    train_df, rest_df = train_test_split(
        df, train_size=train_size, random_state=seed, stratify=df[label_col]
    )
    relative_val = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        rest_df, train_size=relative_val, random_state=seed, stratify=rest_df[label_col]
    )

    train_df = train_df.copy(); train_df["split"] = "train"
    val_df = val_df.copy(); val_df["split"] = "val"
    test_df = test_df.copy(); test_df["split"] = "test"
    return pd.concat([train_df, val_df, test_df]).sort_index()


def normalize_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = "".join(ch for ch in text if ch == "\n" or ch == " " or not unicodedata.category(ch).startswith("C"))
    return " ".join(text.split())


def normalize_image(src_path: Path, dst_path: Path, image_size: int = 224) -> bool:
    img = cv2.imread(str(src_path))
    if img is None:
        return False
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), img)
    return True


def unify(
    df: pd.DataFrame,
    source: str,
    raw_image_dir: Path,
    out_dir: Path,
    image_size: int = 224,
) -> pd.DataFrame:
    if "is_noisy" not in df.columns:
        df["is_noisy"] = False
    if "split" not in df.columns:
        raise ValueError("Missing 'split' column -- run assign-splits before unify.")

    records = []
    images_out = out_dir / "images"
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"unifying {source}"):
        rid = f"{source}_{row.get('id', row.name)}"
        text = normalize_text(row.get("text", ""))

        rel_image_path = ""
        if pd.notna(row.get("image_path")):
            src_img = raw_image_dir / row["image_path"]
            dst_img = images_out / Path(row["image_path"]).name
            if src_img.exists() and normalize_image(src_img, dst_img, image_size):
                rel_image_path = str(Path("images") / Path(row["image_path"]).name)
            else:
                logger.warning("skipping missing/corrupt image for row %s", rid)

        records.append(
            {
                "id": rid,
                "text": text,
                "image_path": rel_image_path,
                "label": int(row["label"]),
                "source": source,
                "is_noisy": bool(row["is_noisy"]),
                "split": row["split"],
            }
        )

    out_df = pd.DataFrame(records, columns=SCHEMA_COLUMNS)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_df in out_df.groupby("split"):
        split_df.to_parquet(out_dir / f"{split_name}.parquet", index=False)
        logger.info("wrote %d rows to %s/%s.parquet", len(split_df), out_dir, split_name)
    return out_df


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p_split = sub.add_parser("assign-splits")
    p_split.add_argument("--source", required=True, choices=["multibanfakedetect", "banfakemm"])
    p_split.add_argument("--input_csv", default=None)
    p_split.add_argument("--seed", type=int, default=42)

    p_unify = sub.add_parser("unify")
    p_unify.add_argument("--source", required=True, choices=["multibanfakedetect", "banfakemm"])
    p_unify.add_argument("--input_csv", required=True)
    p_unify.add_argument("--image_size", type=int, default=224)

    args = parser.parse_args()

    if args.command == "assign-splits":
        set_seed(args.seed)
        raw_dir = PROJECT_ROOT / "data" / "raw" / args.source
        input_csv = Path(args.input_csv) if args.input_csv else raw_dir / "metadata.csv"
        df = pd.read_csv(input_csv)
        df = assign_splits(df, seed=args.seed)
        out_csv = raw_dir / "metadata_with_splits.csv"
        df.to_csv(out_csv, index=False)
        logger.info("Frozen split assignment written to %s", out_csv)

    elif args.command == "unify":
        input_csv = Path(args.input_csv)
        raw_image_dir = input_csv.parent
        df = pd.read_csv(input_csv)
        out_dir = PROJECT_ROOT / "data" / "processed" / args.source
        unify(df, args.source, raw_image_dir, out_dir, args.image_size)


if __name__ == "__main__":
    main()
