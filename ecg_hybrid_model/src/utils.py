"""
utils.py
--------
Visualisation and utility helpers.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import torch
import json, os


SUPERCLASSES  = ["NORM", "MI", "STTC", "CD", "HYP"]
LEAD_NAMES    = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]


# ── ECG plot ──────────────────────────────────────────────────────────────

def plot_ecg(signal: np.ndarray, fs: float = 100.0, title: str = "12-Lead ECG",
             save_path: str | None = None):
    """
    signal : (12, T)  normalised 12-lead ECG.
    Plots in the clinical 3×4 layout.
    """
    T = signal.shape[1]
    t = np.arange(T) / fs

    fig, axes = plt.subplots(3, 4, figsize=(16, 8), sharey=False)
    fig.suptitle(title, fontsize=14, y=1.01)

    for i, ax in enumerate(axes.flatten()):
        ax.plot(t, signal[i], lw=0.8, color="#1a6faf")
        ax.set_title(LEAD_NAMES[i], fontsize=9)
        ax.set_xlabel("s", fontsize=7)
        ax.set_ylabel("norm. mV", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── Attention visualisation ───────────────────────────────────────────────

def plot_attention_weights(attn_weights: np.ndarray, sample_idx: int = 0,
                           head_idx: int = 0, fs: float = 100.0,
                           save_path: str | None = None):
    """
    attn_weights : (B, H, T, T)  from the attention block.
    """
    w = attn_weights[sample_idx, head_idx]       # (T, T)
    T = w.shape[0]
    t = np.arange(T) / (fs / 8)                  # T//8 steps → seconds

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(w, cmap="viridis", aspect="auto",
                   extent=[t[0], t[-1], t[-1], t[0]])
    plt.colorbar(im, ax=ax, label="Attention weight")
    ax.set_title(f"Multi-head Attention Map (head {head_idx})", fontsize=12)
    ax.set_xlabel("Key time (s)")
    ax.set_ylabel("Query time (s)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── Reconstruction visualisation ─────────────────────────────────────────

def plot_reconstruction(original: np.ndarray, reconstruction: np.ndarray,
                        sample_idx: int = 0, save_path: str | None = None):
    """
    original, reconstruction : (B, T, feat_dim) latent-space tensors.
    Plots dimension 0 as a proxy signal.
    """
    orig  = original[sample_idx, :, 0]
    recon = reconstruction[sample_idx, :, 0]
    T = len(orig)

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(orig,  label="Original representation", lw=1.2)
    ax.plot(recon, label="AE Reconstruction",       lw=1.2, linestyle="--", alpha=0.85)
    mse = np.mean((orig - recon) ** 2)
    ax.set_title(f"Autoencoder Reconstruction  (MSE={mse:.5f})", fontsize=11)
    ax.legend()
    ax.set_xlabel("Time step")
    ax.set_ylabel("Dim-0 activation")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── Training history plot ─────────────────────────────────────────────────

def plot_training_history(history: list[dict], save_path: str | None = None):
    epochs     = [h["epoch"]            for h in history]
    train_loss = [h["train_loss"]       for h in history]
    val_auc    = [h["val_auc_macro"]    for h in history]
    val_f1     = [h["val_f1_macro"]     for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].plot(epochs, train_loss, color="#e05c5c", lw=2, label="Train Loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3); axes[0].legend()

    axes[1].plot(epochs, val_auc, color="#2a9d8f", lw=2, label="Val AUC")
    axes[1].plot(epochs, val_f1,  color="#e9c46a", lw=2, label="Val F1")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1); axes[1].grid(True, alpha=0.3); axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── Ablation bar chart ────────────────────────────────────────────────────

def plot_ablation(results_path: str = "results/ablation_results.json",
                  save_path: str | None = None):
    with open(results_path) as f:
        results = json.load(f)

    names = [r["name"] for r in results]
    aucs  = [r["test_auc"] for r in results]
    f1s   = [r["test_f1"]  for r in results]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - width/2, aucs, width, label="AUC-ROC", color="#2a9d8f")
    b2 = ax.bar(x + width/2, f1s,  width, label="F1",      color="#e9c46a")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: Block-wise Contribution to PTB-XL Performance")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── Per-class AUC bar chart ───────────────────────────────────────────────

def plot_per_class_auc(metrics: dict, save_path: str | None = None):
    aucs = [metrics.get(f"auc_{c}", 0.0) for c in SUPERCLASSES]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(SUPERCLASSES, aucs, color=["#264653","#2a9d8f","#e9c46a",
                                              "#f4a261","#e76f51"])
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Per-class AUC-ROC on PTB-XL Test Set")
    ax.set_ylabel("AUC-ROC")
    ax.axhline(y=0.5, color="gray", linestyle="--", lw=1, alpha=0.5, label="Random")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    for bar, v in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── Count parameters ─────────────────────────────────────────────────────

def count_parameters(model: torch.nn.Module) -> dict:
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
