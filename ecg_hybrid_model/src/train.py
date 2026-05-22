"""
train.py
--------
Training loop + Optuna hyperparameter search for the Hybrid ECG Model.

Usage
-----
# Train with config defaults:
    python src/train.py --config configs/config.yaml

# Run Optuna HPO (50 trials):
    python src/train.py --config configs/config.yaml --hpo --n_trials 50

Hyperparameters tuned
---------------------
  lr              : log-uniform  [1e-4, 1e-2]
  weight_decay    : log-uniform  [1e-5, 1e-2]
  dropout         : uniform      [0.1, 0.5]
  lstm_hidden     : categorical  [64, 128, 256]
  gru_hidden      : categorical  [64, 128, 256]
  latent_dim      : categorical  [32, 64, 128]
  recon_weight    : uniform      [0.1, 0.5]
  batch_size      : categorical  [32, 64, 128]

Regularisation techniques employed
-----------------------------------
  1. Dropout                 – applied after CNN stages, LSTM/GRU layers, classifier
  2. L2 weight decay         – via AdamW (decoupled from momentum)
  3. BatchNorm               – in CNN for internal covariate shift reduction
  4. LayerNorm               – after LSTM/GRU for training stability
  5. Cosine annealing LR     – smoother convergence vs step-decay
  6. Gradient clipping       – max_norm=1.0 prevents exploding gradients in RNNs
  7. Early stopping          – monitors val AUC with patience
  8. Mixed-precision (AMP)   – fp16 forward + fp32 gradient accumulation
  9. AE reconstruction loss  – implicit representation regularisation (Block 5)
 10. Label smoothing         – slight soft targets to prevent overconfidence
"""

import os, sys, argparse, yaml, json, time, copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
import optuna
from optuna.samplers import TPESampler
from tqdm import tqdm

# Add src to path when running directly
sys.path.insert(0, str(Path(__file__).parent))

from dataset  import build_dataloaders
from model    import HybridECGModel
from losses   import HybridLoss, compute_pos_weight
from evaluate import evaluate, print_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Helpers ────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict, **overrides) -> HybridECGModel:
    m = cfg["model"]
    t = cfg["training"]
    return HybridECGModel(
        n_leads         = cfg["dataset"]["n_leads"],
        cnn_channels    = m.get("cnn_channels",  64),
        lstm_hidden     = overrides.get("lstm_hidden",  m.get("lstm_hidden",  128)),
        gru_hidden      = overrides.get("gru_hidden",   m.get("gru_hidden",   128)),
        attn_heads      = m.get("attn_heads",    8),
        latent_dim      = overrides.get("latent_dim",   m.get("latent_dim",   64)),
        n_classes       = cfg["dataset"]["n_classes"],
        dropout         = overrides.get("dropout",      m.get("dropout",      0.3)),
    ).to(DEVICE)


# ── Core training function ─────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, scaler, clip_norm=1.0):
    model.train()
    total_loss = cls_loss_sum = recon_loss_sum = 0.0

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=(DEVICE != "cpu")):
            out   = model(x)
            losses = criterion(out, y)

        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(optimizer)
        scaler.update()

        bs = x.size(0)
        total_loss     += losses["total"].item() * bs
        cls_loss_sum   += losses["cls"].item()   * bs
        recon_loss_sum += losses["recon"].item() * bs

    n = len(loader.dataset)
    return {
        "total": total_loss / n,
        "cls":   cls_loss_sum / n,
        "recon": recon_loss_sum / n,
    }


# ── Full training run ──────────────────────────────────────────────────────

def run_training(cfg: dict, **overrides) -> tuple[HybridECGModel, dict]:
    """
    Train the model and return (best_model, best_metrics).
    `overrides` can supply any hyperparameter to override cfg values.
    """
    set_seed(42)
    t_cfg = cfg["training"]

    # ── Data ─────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    # Compute pos_weight on training labels for BCE imbalance correction
    all_labels = torch.cat([y for _, y in train_loader], dim=0)
    pos_weight = compute_pos_weight(all_labels).to(DEVICE)

    # ── Model ─────────────────────────────────────────────────────────────
    model     = build_model(cfg, **overrides)
    criterion = HybridLoss(
        recon_weight = overrides.get("recon_weight", t_cfg.get("recon_loss_weight", 0.3)),
        pos_weight   = pos_weight,
    )

    lr           = overrides.get("lr",           t_cfg["learning_rate"])
    weight_decay = overrides.get("weight_decay", t_cfg["weight_decay"])
    optimizer    = torch.optim.AdamW(model.parameters(), lr=lr,
                                     weight_decay=weight_decay)
    scheduler    = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t_cfg["epochs"], eta_min=lr * 0.01)
    scaler       = GradScaler(enabled=(DEVICE != "cpu"))

    patience      = t_cfg["patience"]
    best_auc      = -1.0
    best_state    = None
    no_improve    = 0
    history       = []

    print(f"\n[Training] {model.n_parameters:,} parameters  |  device: {DEVICE}")

    for epoch in range(1, t_cfg["epochs"] + 1):
        t0 = time.time()
        train_losses = train_one_epoch(model, train_loader, optimizer,
                                       criterion, scaler)
        val_metrics  = evaluate(model, val_loader, DEVICE)
        scheduler.step()

        val_auc = val_metrics["auc_macro"]
        elapsed = time.time() - t0

        print(f"  Epoch {epoch:03d}/{t_cfg['epochs']}  "
              f"train_loss={train_losses['total']:.4f}  "
              f"val_auc={val_auc:.4f}  "
              f"val_f1={val_metrics['f1_macro']:.4f}  "
              f"({elapsed:.1f}s)")

        history.append({
            "epoch": epoch,
            "train_loss": train_losses["total"],
            **{f"val_{k}": v for k, v in val_metrics.items()},
        })

        if val_auc > best_auc:
            best_auc   = val_auc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [Early stopping] No improvement for {patience} epochs.")
                break

    # Restore best checkpoint and evaluate on test set
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, DEVICE)
    print_metrics(test_metrics, "Test")

    return model, {"history": history, "test": test_metrics, "best_val_auc": best_auc}


# ── Optuna objective ───────────────────────────────────────────────────────

def optuna_objective(trial: optuna.Trial, cfg: dict) -> float:
    """
    Optuna objective function.  Returns best-val-AUC (maximise).
    """
    overrides = {
        "lr":           trial.suggest_float("lr",           1e-4, 1e-2,  log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2,  log=True),
        "dropout":      trial.suggest_float("dropout",      0.1,  0.5),
        "lstm_hidden":  trial.suggest_categorical("lstm_hidden",  [64, 128, 256]),
        "gru_hidden":   trial.suggest_categorical("gru_hidden",   [64, 128, 256]),
        "latent_dim":   trial.suggest_categorical("latent_dim",   [32, 64, 128]),
        "recon_weight": trial.suggest_float("recon_weight",  0.1,  0.5),
    }
    # Shorten training for HPO
    hpo_cfg = copy.deepcopy(cfg)
    hpo_cfg["training"]["epochs"]  = 15
    hpo_cfg["training"]["patience"] = 5

    _, results = run_training(hpo_cfg, **overrides)
    return results["best_val_auc"]


# ── Entry point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Hybrid ECG Model")
    parser.add_argument("--config",    default="configs/config.yaml")
    parser.add_argument("--hpo",       action="store_true", help="Run Optuna HPO")
    parser.add_argument("--n_trials",  type=int, default=30, help="Optuna trials")
    parser.add_argument("--save_dir",  default="results/")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.save_dir, exist_ok=True)

    if args.hpo:
        print(f"\n[HPO] Starting Optuna search ({args.n_trials} trials) …")
        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=42),
            study_name="hybrid_ecg_hpo",
        )
        study.optimize(lambda t: optuna_objective(t, cfg),
                       n_trials=args.n_trials, show_progress_bar=True)

        print("\n[HPO] Best trial:")
        trial = study.best_trial
        print(f"  Value (val AUC) : {trial.value:.4f}")
        for k, v in trial.params.items():
            print(f"  {k}: {v}")

        # Save best params
        with open(os.path.join(args.save_dir, "best_hparams.json"), "w") as f:
            json.dump(trial.params, f, indent=2)

        # Retrain full model with best hyperparameters
        print("\n[HPO] Retraining full model with best params …")
        model, results = run_training(cfg, **trial.params)

    else:
        model, results = run_training(cfg)

    # Save model + results
    torch.save(model.state_dict(),
               os.path.join(args.save_dir, "best_model.pt"))
    with open(os.path.join(args.save_dir, "results.json"), "w") as f:
        json.dump({k: v for k, v in results["test"].items()
                   if not isinstance(v, torch.Tensor)}, f, indent=2)

    print(f"\nModel saved to {args.save_dir}/best_model.pt")


if __name__ == "__main__":
    main()
