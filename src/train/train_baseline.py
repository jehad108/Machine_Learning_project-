"""Phase 3 - classical ML baseline training (implementation.md Section 4).

Runs entirely on CPU so it never touches the Kaggle GPU quota (Section 2.1):
schedule it first or alongside the GPU-bound proposed-model training.

Usage:
    python -m src.train.train_baseline --config configs/baseline.yaml
"""
import argparse
import pickle

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.naive_bayes import GaussianNB

from src.models.classical_baseline import ImageFeaturizer, TextFeaturizer, build_ensemble, build_models
from src.utils.config import load_config, prepare_run_dir, resolve_path, save_metrics, set_seed
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _to_dense_if_needed(model, X):
    if issparse(X) and isinstance(model, GaussianNB):
        return X.toarray()
    return X


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run_dir = prepare_run_dir(cfg)

    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")

    text_feat_cfg = cfg["features"]["text"]
    text_featurizer = TextFeaturizer(
        text_feat_cfg["tfidf_word_max_features"], text_feat_cfg["tfidf_word_ngram_range"],
        text_feat_cfg["tfidf_char_max_features"], text_feat_cfg["tfidf_char_ngram_range"],
    )
    image_featurizer = ImageFeaturizer()

    logger.info("featurizing train split (%d rows)", len(train_df))
    X_train_text = text_featurizer.fit_transform(train_df["text"].fillna(""))
    X_train_image = image_featurizer.transform_paths(train_df["image_path"].fillna(""), processed_dir)
    from scipy.sparse import hstack
    X_train = hstack([X_train_text, X_train_image]).tocsr()
    y_train = train_df["label"].to_numpy()

    logger.info("featurizing val split (%d rows)", len(val_df))
    X_val_text = text_featurizer.transform(val_df["text"].fillna(""))
    X_val_image = image_featurizer.transform_paths(val_df["image_path"].fillna(""), processed_dir)
    X_val = hstack([X_val_text, X_val_image]).tocsr()
    y_val = val_df["label"].to_numpy()

    models = build_models(cfg["models"])
    val_metrics = {}
    for name, model in models.items():
        logger.info("training %s", name)
        model.fit(_to_dense_if_needed(model, X_train), y_train)
        preds = model.predict(_to_dense_if_needed(model, X_val))
        acc = float((preds == y_val).mean())
        val_metrics[name] = {"val_accuracy": acc}
        logger.info("%s val_accuracy=%.4f", name, acc)
        joblib.dump(model, run_dir / f"{name}.joblib")

    ensemble = build_ensemble(models, cfg["ensemble"])
    if ensemble is not None:
        logger.info("training ensemble (%s)", cfg["ensemble"]["method"])
        ensemble.fit(X_train.toarray() if any(
            isinstance(models[n], GaussianNB) for n in cfg["ensemble"]["members"]
        ) else X_train, y_train)
        preds = ensemble.predict(X_val.toarray() if any(
            isinstance(models[n], GaussianNB) for n in cfg["ensemble"]["members"]
        ) else X_val)
        acc = float((preds == y_val).mean())
        val_metrics["ensemble"] = {"val_accuracy": acc}
        logger.info("ensemble val_accuracy=%.4f", acc)
        joblib.dump(ensemble, run_dir / "ensemble.joblib")

    with open(run_dir / "text_featurizer.pkl", "wb") as f:
        pickle.dump(text_featurizer, f)

    save_metrics(run_dir, val_metrics)
    logger.info("done. artifacts written to %s", run_dir)


if __name__ == "__main__":
    main()
