"""Phase 1 - Noise Injection.

Applies parametrized, realistic Bangla text noise and image noise to the
*training* split of MultiBanFakeDetect only, following the Word Corruption
Rate design in implementation.md Section 9.1. A clean copy is always kept
alongside the noisy one so a no-noise ablation stays possible.

Usage:
    python -m src.data.noise_injection --input_csv data/raw/multibanfakedetect/metadata.csv \
        --output_dir data/interim/multibanfakedetect_noisy --rate 0.3
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from src.utils.config import PROJECT_ROOT, set_seed
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Bangla keyboard-proximity confusable pairs for a lightweight typo simulator.
# Not exhaustive -- extend as needed; approximates Avro/Bijoy layout adjacency.
_CONFUSABLES = {
    "া": "ি", "ি": "ী", "ু": "ূ", "ে": "ৈ", "ো": "ৌ",
    "ক": "খ", "গ": "ঘ", "চ": "ছ", "জ": "ঝ", "ট": "ঠ",
    "ড": "ঢ", "ত": "থ", "দ": "ধ", "প": "ফ", "ব": "ভ",
    "স": "শ", "র": "ড়",
}
_MATRAS = "ািীুূেৈোৌং঺্"  # dependent vowel signs / chandrabindu / hasant, droppable


def _corrupt_word(word: str, rng: random.Random) -> str:
    if len(word) < 2:
        return word
    op = rng.choice(["typo", "drop_matra", "swap"])
    chars = list(word)

    if op == "typo":
        idx = rng.randrange(len(chars))
        if chars[idx] in _CONFUSABLES:
            chars[idx] = _CONFUSABLES[chars[idx]]
    elif op == "drop_matra":
        matra_positions = [i for i, c in enumerate(chars) if c in _MATRAS]
        if matra_positions:
            del chars[rng.choice(matra_positions)]
    elif op == "swap" and len(chars) >= 3:
        i = rng.randrange(len(chars) - 1)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]

    return "".join(chars)


def corrupt_text(text: str, rate: float, rng: random.Random) -> str:
    """Corrupt ~`rate` fraction of words, matching the Word Corruption Rate
    ablation design (10/20/30/40%) referenced in implementation.md 9.1."""
    words = str(text).split()
    n_to_corrupt = max(1, int(len(words) * rate)) if words else 0
    targets = set(rng.sample(range(len(words)), min(n_to_corrupt, len(words))))
    return " ".join(
        _corrupt_word(w, rng) if i in targets else w for i, w in enumerate(words)
    )


def corrupt_image(image_path: Path, out_path: Path, rng: random.Random) -> None:
    """Apply one of: JPEG compression artifact, Gaussian blur, occlusion patch,
    or brightness/contrast shift -- via albumentations (implementation.md Phase 1)."""
    import albumentations as A

    img = cv2.imread(str(image_path))
    if img is None:
        logger.warning("could not read image %s, copying as-is", image_path)
        shutil.copy(image_path, out_path)
        return

    transform = A.OneOf(
        [
            A.ImageCompression(quality_lower=20, quality_upper=50, p=1.0),
            A.GaussianBlur(blur_limit=(5, 9), p=1.0),
            A.CoarseDropout(max_holes=3, max_height=32, max_width=32, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
        ],
        p=1.0,
    )
    augmented = transform(image=img)["image"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), augmented)


def run(input_csv: Path, output_dir: Path, rate: float, seed: int, split_col: str = "split") -> None:
    set_seed(seed)
    rng = random.Random(seed)

    df = pd.read_csv(input_csv)
    if split_col not in df.columns:
        raise ValueError(
            f"'{split_col}' column missing -- run the frozen train/val/test split "
            "assignment before noise injection (see implementation.md Section 3)."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    images_out = output_dir / "images"
    raw_image_dir = input_csv.parent

    noisy_rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"injecting noise (rate={rate})"):
        row = row.to_dict()
        is_train = row[split_col] == "train"

        if is_train and "text" in row and pd.notna(row["text"]):
            row["text"] = corrupt_text(row["text"], rate, rng)

        if is_train and "image_path" in row and pd.notna(row["image_path"]):
            src_img = raw_image_dir / row["image_path"]
            dst_img = images_out / row["image_path"]
            if src_img.exists():
                corrupt_image(src_img, dst_img, rng)
                row["image_path"] = str(Path(row["image_path"]))

        row["is_noisy"] = bool(is_train)
        noisy_rows.append(row)

    out_df = pd.DataFrame(noisy_rows)
    out_csv = output_dir / "metadata_noisy.csv"
    out_df.to_csv(out_csv, index=False)
    logger.info("Wrote noise-injected metadata (rate=%.2f) to %s", rate, out_csv)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--rate", type=float, default=0.3, help="word corruption rate, 0-1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run(Path(args.input_csv), PROJECT_ROOT / args.output_dir, args.rate, args.seed)


if __name__ == "__main__":
    main()
