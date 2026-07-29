"""Metric computation shared by evaluate.py (implementation.md Section 4)."""
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def compute_classification_metrics(y_true, y_pred, y_prob=None) -> dict:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["roc_auc"] = float("nan")  # e.g. only one class present in y_true
    return metrics


def generalization_gap(indomain_metrics: dict, adversarial_metrics: dict) -> dict:
    """gap = metric_indomain - metric_adversarial, per pipeline.sty's definition."""
    return {
        key: indomain_metrics[key] - adversarial_metrics[key]
        for key in indomain_metrics
        if key in adversarial_metrics
    }
