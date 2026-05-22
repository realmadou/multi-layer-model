"""
ablation.py
-----------
Systematic ablation study for the Hybrid ECG Model.

We progressively add architectural blocks to quantify each one's contribution:

  Run 0  │ CNN only                               (1 block)
  Run 1  │ CNN + BiLSTM                           (2 blocks)
  Run 2  │ CNN + BiLSTM + GRU                     (3 blocks)
  Run 3  │ CNN + BiLSTM + GRU + Attention         (4 blocks)
  Run 4  │ CNN + BiLSTM + GRU + Attention + AE    (5 blocks) ← full model

Metrics reported per run:
  • AUC-ROC (macro)
  • F1 (macro)
  • #Parameters
  • Training time / epoch (s)

Results are saved as results/ablation_results.json and a LaTeX table is
printed to stdout.

Usage
-----
    python src/ablation.py --config configs/config.yaml
"""

import os, sys, json, copy, time, argparse, yaml
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from dataset  import build_dataloaders
from model    import HybridECGModel
from losses   import HybridLoss, compute_pos_weight
from evaluate import evaluate, print_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Ablation configurations ──────────────────────────────────────────────

ABLATION_CONFIGS = [
    dict(name="CNN only",
         use_bilstm=False, use_gru=False, use_attention=False, use_autoencoder=False),
    dict(name="+ BiLSTM",
         use_bilstm=True,  use_gru=False, use_attention=False, use_autoencoder=False),
    dict(name="+ GRU",
         use_bilstm=True,  use_gru=True,  use_attention=False, use_autoencoder=False),
    dict(name="+ Attention",
         use_bilstm=True,  use_gru=True,  use_attention=True,  use_autoencoder=False),
    dict(name="+ Autoencoder (Full)",
         use_bilstm=True,  use_gru=True,  use_attention=True,  use_autoencoder=True),
]


def run_ablation_config(cfg: dict, ab_cfg: dict,
                        train_loader, val_loader, test_loader,
                        pos_weight: torch.Tensor) -> dict:
    t_cfg = cfg["training"]
    m_cfg = cfg["model"]

    # Build model with ablation flags
    model = HybridECGModel(
        n_leads         = cfg["dataset"]["n_leads"],
        cnn_channels    = m_cfg.get("cnn_channels",  64),
        lstm_hidden     = m_cfg.get("lstm_hidden",   128),
        gru_hidden      = m_cfg.get("gru_hidden",    128),
        attn_heads      = m_cfg.get("attn_heads",    8),
        latent_dim      = m_cfg.get("latent_dim",    64),
        n_classes       = cfg["dataset"]["n_classes"],
        dropout         = m_cfg.get("dropout",       0.3),
        use_bilstm      = ab_cfg["use_bilstm"],
        use_gru         = ab_cfg["use_gru"],
        use_attention   = ab_cfg["use_attention"],
        use_autoencoder = ab_cfg["use_autoencoder"],
    ).to(DEVICE)

    criterion = HybridLoss(
        recon_weight = t_cfg.get("recon_loss_weight", 0.3),
        pos_weight   = pos_weight,
    )
    optimizer  = torch.optim.AdamW(model.parameters(),
                                   lr=t_cfg["learning_rate"],
                                   weight_decay=t_cfg["weight_decay"])
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t_cfg["epochs"], eta_min=t_cfg["learning_rate"] * 0.01)
    scaler     = GradScaler(enabled=(DEVICE != "cpu"))

    best_val_auc  = -1.0
    best_state    = None
    patience      = t_cfg["patience"]
    no_improve    = 0
    epoch_times   = []

    for epoch in range(1, t_cfg["epochs"] + 1):
        model.train()
        t0 = time.time()

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(DEVICE != "cpu")):
                out    = model(x)
                losses = criterion(out, y)
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        epoch_times.append(time.time() - t0)
        scheduler.step()

        val_m  = evaluate(model, val_loader, DEVICE)
        val_auc = val_m["auc_macro"]

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state   = copy.deepcopy(model.state_dict())
            no_improve   = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    test_m = evaluate(model, test_loader, DEVICE)

    return {
        "name":         ab_cfg["name"],
        "n_params":     model.n_parameters,
        "test_auc":     test_m["auc_macro"],
        "test_f1":      test_m["f1_macro"],
        "test_precision": test_m["precision"],
        "test_recall":  test_m["recall"],
        "mean_epoch_time_s": float(np.mean(epoch_times)),
        "blocks_used":  sum([True,                   # CNN always
                             ab_cfg["use_bilstm"],
                             ab_cfg["use_gru"],
                             ab_cfg["use_attention"],
                             ab_cfg["use_autoencoder"]]),
    }


def print_latex_table(results: list[dict]):
    """Print a LaTeX-formatted ablation table."""
    print("\n% ── Ablation Study Results (LaTeX) ────────────────────────────\n")
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Ablation study: progressive block addition on PTB-XL test set.}")
    print(r"\begin{tabular}{lccccr}")
    print(r"\toprule")
    print(r"Configuration & Blocks & AUC$\uparrow$ & F1$\uparrow$ & "
          r"Recall$\uparrow$ & \#Params \\")
    print(r"\midrule")
    for r in results:
        print(f"  {r['name']:<30} & {r['blocks_used']} & "
              f"{r['test_auc']:.4f} & {r['test_f1']:.4f} & "
              f"{r['test_recall']:.4f} & {r['n_params']:,} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print()


def print_ascii_table(results: list[dict]):
    """Print a compact ASCII ablation table."""
    header = (f"{'Configuration':<30} {'Blocks':>6} {'AUC':>7} "
              f"{'F1':>7} {'Recall':>7} {'Params':>10}  {'t/epoch':>8}")
    sep = "─" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for r in results:
        print(f"{r['name']:<30} {r['blocks_used']:>6} {r['test_auc']:>7.4f} "
              f"{r['test_f1']:>7.4f} {r['test_recall']:>7.4f} "
              f"{r['n_params']:>10,}  {r['mean_epoch_time_s']:>7.1f}s")
    print(sep + "\n")


# ── Entry point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ablation Study")
    parser.add_argument("--config",   default="configs/config.yaml")
    parser.add_argument("--save_dir", default="results/")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.save_dir, exist_ok=True)

    # Build dataloaders once (shared across all ablation runs)
    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    all_labels = torch.cat([y for _, y in train_loader], dim=0)
    pos_weight = compute_pos_weight(all_labels).to(DEVICE)

    all_results = []
    for i, ab_cfg in enumerate(ABLATION_CONFIGS):
        print(f"\n{'═'*60}")
        print(f"  Ablation {i+1}/{len(ABLATION_CONFIGS)} : {ab_cfg['name']}")
        print(f"{'═'*60}")

        result = run_ablation_config(
            cfg, ab_cfg, train_loader, val_loader, test_loader, pos_weight)
        all_results.append(result)
        print(f"  ✓ AUC={result['test_auc']:.4f}  F1={result['test_f1']:.4f}")

    # ── Print results ────────────────────────────────────────────────────
    print_ascii_table(all_results)
    print_latex_table(all_results)

    # Save as JSON
    save_path = os.path.join(args.save_dir, "ablation_results.json")
    with open(save_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Ablation results saved to {save_path}")


if __name__ == "__main__":
    main()
