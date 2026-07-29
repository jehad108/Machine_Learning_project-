"""Classical ML baseline suite (implementation.md Section 4, Phase 3): TF-IDF
+ pooled image features feeding a suite of classical algorithms plus an
optional voting/stacking ensemble, so Phase 4's gap analysis has more than a
single baseline to compare the proposed architecture against."""
import importlib

import numpy as np
import torch
from PIL import Image
from scipy.sparse import hstack
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50


def _import_class(dotted_path: str):
    module_path, class_name = dotted_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), class_name)


class TextFeaturizer:
    def __init__(self, word_max_features: int, word_ngram_range, char_max_features: int, char_ngram_range):
        self.word_vectorizer = TfidfVectorizer(max_features=word_max_features, ngram_range=tuple(word_ngram_range))
        self.char_vectorizer = TfidfVectorizer(
            max_features=char_max_features, ngram_range=tuple(char_ngram_range), analyzer="char_wb"
        )

    def fit_transform(self, texts):
        word_feats = self.word_vectorizer.fit_transform(texts)
        char_feats = self.char_vectorizer.fit_transform(texts)
        return hstack([word_feats, char_feats]).tocsr()

    def transform(self, texts):
        word_feats = self.word_vectorizer.transform(texts)
        char_feats = self.char_vectorizer.transform(texts)
        return hstack([word_feats, char_feats]).tocsr()


class ImageFeaturizer:
    """Frozen pretrained-CNN pooled features -- a cheap, non-learned image
    representation appropriate for classical models (no gradient updates)."""

    def __init__(self, device: str = "cpu"):
        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)
        model.fc = torch.nn.Identity()  # expose the 2048-d pooled feature
        model.eval()
        self.model = model.to(device)
        self.device = device
        self.transform = weights.transforms()

    @torch.no_grad()
    def transform_paths(self, image_paths, base_dir) -> np.ndarray:
        feats = []
        for rel_path in image_paths:
            if rel_path:
                img = Image.open(base_dir / rel_path).convert("RGB")
            else:
                img = Image.new("RGB", (224, 224))
            tensor = self.transform(img).unsqueeze(0).to(self.device)
            feats.append(self.model(tensor).squeeze(0).cpu().numpy())
        return np.stack(feats)


def build_models(models_cfg: list) -> dict:
    models = {}
    for entry in models_cfg:
        cls = _import_class(entry["type"])
        models[entry["name"]] = cls(**(entry.get("params") or {}))
    return models


def build_ensemble(models: dict, ensemble_cfg: dict):
    if not ensemble_cfg.get("enabled"):
        return None
    members = [(name, models[name]) for name in ensemble_cfg["members"]]
    if ensemble_cfg["method"] == "stacking":
        return StackingClassifier(estimators=members, final_estimator=models[ensemble_cfg["members"][0]])
    return VotingClassifier(estimators=members, voting="hard")
