"""Config loading, seeding, and run-directory setup shared by every script.

Everything under src/ reads paths and hyperparameters through this module
instead of hardcoding them, so the same scripts run unchanged across the
team's machines and on Kaggle (see implementation.md, Section 1 rule).
"""
import hashlib
import json
import os
import random
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    cfg["_config_hash"] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_path(relative_path: str) -> Path:
    p = Path(relative_path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def prepare_run_dir(cfg: dict) -> Path:
    """Create experiments/<output_dir>/ and drop a frozen copy of the config
    used for this run, so every experiment is reproducible from its own
    folder alone (implementation.md, Section 2)."""
    run_dir = resolve_path(cfg["output_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run_dir


def save_metrics(run_dir: Path, metrics: dict, filename: str = "metrics.json") -> None:
    with open(Path(run_dir) / filename, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
