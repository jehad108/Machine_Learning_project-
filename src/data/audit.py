"""Phase 0 - Data Audit & EDA.

Profiles class balance, text length, image resolution, and duplicate /
near-duplicate samples for a raw dataset, independent of the other
pipeline phases so it can run the moment raw data lands in data/raw/.

Usage:
    python -m src.data.audit --source multibanfakedetect
    python -m src.data.audit --source banfakemm
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.utils.config import PROJECT_ROOT
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _duplicate_text_ids(texts: pd.Series) -> list:
    """Exact + near-duplicate detection via MinHash (falls back to exact-match
    only if `datasketch` isn't installed)."""
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        logger.warning("datasketch not installed; falling back to exact-duplicate text check only")
        dupes = texts[texts.duplicated(keep=False)]
        return dupes.index.tolist()

    lsh = MinHashLSH(threshold=0.85, num_perm=64)
    minhashes = {}
    for idx, text in texts.items():
        m = MinHash(num_perm=64)
        for token in str(text).split():
            m.update(token.encode("utf8"))
        minhashes[idx] = m
        lsh.insert(str(idx), m)

    seen_pairs, dup_ids = set(), set()
    for idx, m in minhashes.items():
        for match in lsh.query(m):
            if match != str(idx) and (match, idx) not in seen_pairs and (idx, match) not in seen_pairs:
                seen_pairs.add((idx, match))
                dup_ids.add(idx)
                dup_ids.add(int(match) if str(match).isdigit() else match)
    return list(dup_ids)


def _duplicate_image_ids(image_paths: pd.Series, base_dir: Path) -> list:
    try:
        import imagehash
    except ImportError:
        logger.warning("imagehash not installed; skipping image duplicate detection")
        return []

    hashes = {}
    for idx, rel_path in tqdm(image_paths.items(), desc="hashing images"):
        full_path = base_dir / rel_path
        if not full_path.exists():
            continue
        try:
            h = imagehash.phash(Image.open(full_path))
        except Exception as e:  # corrupt/unsupported image file
            logger.warning("could not hash %s: %s", full_path, e)
            continue
        hashes[idx] = h

    seen, dup_ids = {}, set()
    for idx, h in hashes.items():
        bucket = str(h)
        if bucket in seen:
            dup_ids.add(idx)
            dup_ids.add(seen[bucket])
        else:
            seen[bucket] = idx
    return list(dup_ids)


def audit(df: pd.DataFrame, image_base_dir: Path, source_name: str) -> dict:
    summary = {"source": source_name, "n_rows": len(df)}

    if "label" in df.columns:
        summary["class_balance"] = dict(Counter(df["label"]))

    if "text" in df.columns:
        lengths = df["text"].astype(str).str.split().str.len()
        summary["text_length"] = {
            "mean": float(lengths.mean()),
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "p50": float(lengths.median()),
        }
        summary["duplicate_text_row_ids"] = _duplicate_text_ids(df["text"])

    if "image_path" in df.columns:
        resolutions = []
        for rel_path in tqdm(df["image_path"].dropna(), desc="scanning image resolutions"):
            full_path = image_base_dir / rel_path
            if full_path.exists():
                try:
                    with Image.open(full_path) as im:
                        resolutions.append(im.size)
                except Exception as e:
                    logger.warning("could not open %s: %s", full_path, e)
        if resolutions:
            widths, heights = zip(*resolutions)
            summary["image_resolution"] = {
                "mean_width": sum(widths) / len(widths),
                "mean_height": sum(heights) / len(heights),
                "n_scanned": len(resolutions),
            }
        summary["duplicate_image_row_ids"] = _duplicate_image_ids(df["image_path"], image_base_dir)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, choices=["multibanfakedetect", "banfakemm"])
    parser.add_argument("--input_csv", default=None, help="override path to the raw metadata CSV")
    args = parser.parse_args()

    raw_dir = PROJECT_ROOT / "data" / "raw" / args.source
    input_csv = Path(args.input_csv) if args.input_csv else raw_dir / "metadata.csv"

    if not input_csv.exists():
        logger.error(
            "%s not found. Download the raw dataset into data/raw/%s/ first "
            "(see implementation.md Section 1 / pipeline.sty).",
            input_csv, args.source,
        )
        raise SystemExit(1)

    df = pd.read_csv(input_csv)
    summary = audit(df, raw_dir, args.source)

    out_dir = PROJECT_ROOT / "experiments" / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.source}_eda_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Wrote EDA summary to %s", out_path)


if __name__ == "__main__":
    main()
