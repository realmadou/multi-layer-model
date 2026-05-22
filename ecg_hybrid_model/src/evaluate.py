"""
evaluate.py
-----------
Evaluation metrics for multi-label ECG classification.

Metrics reported (all macro-averaged unless noted):
  • AUC-ROC      – area under ROC curve per class, then macro-average
  • F1 score     – per-class and macro
  • Precision    – macro
  • Recall       – macro
  • Hamming loss – fraction of incorrectly predicted labels
  • Subset accuracy (exact match ratio)
"""

import numpy as np
import torch
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                              recall_score, hamming_loss,
                              accuracy_score, classification_report)

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


@torch.no_grad()
def evaluate(model, loader, device: str, threshold: float = 0.5) -> dict:
    """
    Run the model over the dataloader and compute all metrics.

    Returns a dict of scalar metric values.
    """
    model.eval()
    all_logits, all_labels = [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.cuda.amp.autocast(enabled=(device != "cpu")):
            out = model(x)
        all_logits.append(out["logits"].cpu().float().numpy())
        all_labels.append(y.cpu().float().numpy())

    logits = np.concatenate(all_logits, axis=0)     # (N, C)
    labels = np.concatenate(all_labels, axis=0)     # (N, C)
    probs  = sigmoid(logits)
    preds  = (probs >= threshold).astype(int)

    # ── per-class AUC ───────────────────────────────────────────────────
    aucs = []
    for c in range(labels.shape[1]):
        try:
            aucs.append(roc_auc_score(labels[:, c], probs[:, c]))
        except ValueError:
            aucs.append(float("nan"))   # class not present in split

    macro_auc = np.nanmean(aucs)

    metrics = {
        "auc_macro":    macro_auc,
        "f1_macro":     f1_score(labels, preds, average="macro", zero_division=0),
        "precision":    precision_score(labels, preds, average="macro", zero_division=0),
        "recall":       recall_score(labels, preds, average="macro", zero_division=0),
        "hamming_loss": hamming_loss(labels, preds),
        "subset_acc":   accuracy_score(labels, preds),
    }

    # Per-class AUC
    for i, cls in enumerate(SUPERCLASSES):
        metrics[f"auc_{cls}"] = aucs[i]

    return metrics


def print_metrics(metrics: dict, split: str = "Test"):
    pad = 25
    print(f"\n{'─'*50}")
    print(f"  {split} Results")
    print(f"{'─'*50}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<{pad}}: {v:.4f}")
    print(f"{'─'*50}\n")
