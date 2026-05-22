"""
losses.py
---------
Combined loss for the hybrid ECG model.

Total loss = BCE (multi-label classification) + λ · MSE (AE reconstruction)

The reconstruction term acts as an auxiliary objective that:
  1. Prevents representational collapse in the latent space.
  2. Provides a free anomaly-detection signal at inference.
  3. Acts as an implicit regulariser (the encoder must preserve signal info).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridLoss(nn.Module):
    """
    Parameters
    ----------
    recon_weight : float – λ in the loss formula (0.0 disables AE loss).
    pos_weight   : Tensor – per-class positive weight for class imbalance.
    """

    def __init__(self, recon_weight: float = 0.3,
                 pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.recon_weight = recon_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")
        self.mse = nn.MSELoss(reduction="mean")

    def forward(self, output: dict, targets: torch.Tensor) -> dict:
        """
        Parameters
        ----------
        output  : dict returned by HybridECGModel.forward()
        targets : (B, n_classes) float multi-hot labels

        Returns
        -------
        dict:
            total  – scalar combined loss
            cls    – classification BCE loss
            recon  – reconstruction MSE loss (0 if AE disabled)
        """
        cls_loss   = self.bce(output["logits"], targets)
        recon_loss = torch.tensor(0.0, device=targets.device)

        if (output["reconstruction"] is not None and
                output["original"] is not None and
                self.recon_weight > 0.0):
            recon_loss = self.mse(output["reconstruction"], output["original"])

        total = cls_loss + self.recon_weight * recon_loss

        return {
            "total": total,
            "cls":   cls_loss,
            "recon": recon_loss,
        }


def compute_pos_weight(labels: torch.Tensor) -> torch.Tensor:
    """
    Compute per-class positive weights for BCEWithLogitsLoss to handle
    class imbalance in PTB-XL (NORM is the majority class).

    pos_weight[c] = (#negatives_c) / (#positives_c)
    """
    n_pos = labels.sum(dim=0).clamp(min=1)
    n_neg = len(labels) - n_pos
    return (n_neg / n_pos).clamp(max=10.0)    # cap at 10× to avoid instability
