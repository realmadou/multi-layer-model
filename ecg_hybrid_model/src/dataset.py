"""
dataset.py
----------
PTB-XL ECG Dataset Loading and Preprocessing

Dataset Reference:
    Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2020).
    PTB-XL, a large publicly available electrocardiography dataset.
    Nature Scientific Data, 7(1), 154. https://doi.org/10.1038/s41597-020-0495-6

    PhysioNet: https://physionet.org/content/ptb-xl/1.0.3/

The dataset contains 21,799 12-lead ECG recordings of 10 seconds at 100 Hz/500 Hz.
We use the 100 Hz version (1000 time steps) for computational efficiency.
Labels are grouped into 5 superclasses: NORM, MI, STTC, CD, HYP.
"""

import os
import ast
import numpy as np
import pandas as pd
import wfdb
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MultiLabelBinarizer
from scipy.signal import butter, filtfilt
import warnings

warnings.filterwarnings("ignore")

# ── Superclass label mapping (PTB-XL diagnostic superclasses) ──────────────
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


# ── Signal preprocessing helpers ───────────────────────────────────────────

def bandpass_filter(signal: np.ndarray, lowcut: float = 0.5, highcut: float = 40.0,
                    fs: float = 100.0, order: int = 4) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to remove baseline wander and HF noise."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal, axis=0)


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Z-score normalization per lead."""
    mean = signal.mean(axis=0, keepdims=True)
    std  = signal.std(axis=0, keepdims=True) + 1e-8
    return (signal - mean) / std


def augment_signal(signal: np.ndarray, fs: float = 100.0) -> np.ndarray:
    """
    Light on-the-fly augmentation:
      1. Random Gaussian noise injection
      2. Random amplitude scaling (±10 %)
      3. Random time shift (±50 ms)
    """
    # 1. Additive noise
    noise = np.random.normal(0, 0.01, signal.shape)
    signal = signal + noise

    # 2. Amplitude scaling
    scale = np.random.uniform(0.90, 1.10)
    signal = signal * scale

    # 3. Random time-shift via roll
    shift = int(np.random.uniform(-0.05, 0.05) * fs)   # ±50 ms
    if shift != 0:
        signal = np.roll(signal, shift, axis=0)

    return signal


# ── Dataset class ──────────────────────────────────────────────────────────

class PTBXLDataset(Dataset):
    """
    PyTorch Dataset for PTB-XL ECG classification.

    Parameters
    ----------
    data_path   : str   – Root directory of the PTB-XL download.
    folds       : list  – Which PTB-XL strat_folds to include.
    sampling_rate: int  – 100 or 500 Hz.
    augment     : bool  – Apply training-time augmentation.
    """

    def __init__(self, data_path: str, folds: list[int],
                 sampling_rate: int = 100, augment: bool = False):
        self.data_path     = data_path
        self.sampling_rate = sampling_rate
        self.augment       = augment

        # ── Load metadata ──────────────────────────────────────────────
        meta_path = os.path.join(data_path, "ptbxl_database.csv")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"PTB-XL metadata not found at {meta_path}.\n"
                "Run scripts/download_data.sh or see README for download instructions."
            )

        df = pd.read_csv(meta_path, index_col="ecg_id")
        df.scp_codes = df.scp_codes.apply(ast.literal_eval)

        # ── Load SCP statement reference ───────────────────────────────
        scp_df = pd.read_csv(os.path.join(data_path, "scp_statements.csv"), index_col=0)
        scp_df = scp_df[scp_df.diagnostic == 1]

        def aggregate_superclass(y_dict):
            labels = set()
            for code, prob in y_dict.items():
                if code in scp_df.index and prob >= 100:
                    sc = scp_df.loc[code, "diagnostic_class"]
                    if sc in SUPERCLASSES:
                        labels.add(sc)
            return list(labels)

        df["superclass"] = df.scp_codes.apply(aggregate_superclass)

        # Keep only labelled records that fall in the requested folds
        df = df[df["strat_fold"].isin(folds)]
        df = df[df["superclass"].map(len) > 0]

        self.df = df.reset_index()

        # ── Build multi-hot label matrix ───────────────────────────────
        mlb = MultiLabelBinarizer(classes=SUPERCLASSES)
        self.labels = mlb.fit_transform(df["superclass"]).astype(np.float32)

        # ── File path column depending on sampling rate ─────────────────
        self.path_col = "filename_hr" if sampling_rate == 500 else "filename_lr"

    # ── helpers ────────────────────────────────────────────────────────────

    def _load_signal(self, idx: int) -> np.ndarray:
        rel_path = self.df.loc[idx, self.path_col]
        full_path = os.path.join(self.data_path, rel_path)
        record = wfdb.rdsamp(full_path)
        signal = record[0]          # shape: (timesteps, 12)
        return signal.astype(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        signal = self._load_signal(idx)                     # (T, 12)
        signal = bandpass_filter(signal, fs=self.sampling_rate)
        signal = normalize_signal(signal)

        if self.augment:
            signal = augment_signal(signal, fs=self.sampling_rate)

        # Reshape → (12, T)  (channels-first for Conv1d)
        signal = signal.T.astype(np.float32)

        label  = self.labels[idx]
        return torch.from_numpy(signal), torch.from_numpy(label)


# ── Convenience DataLoader factory ─────────────────────────────────────────

def build_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders from the config dict.

    PTB-XL recommended split (from the paper):
      • Train  : folds 1-8
      • Val    : fold 9
      • Test   : fold 10
    We further honour cfg['dataset']['train_folds'] / val_fold / test_fold
    if specified, defaulting to the paper's split.
    """
    ds_cfg   = cfg["dataset"]
    tr_cfg   = cfg["training"]
    data_path = ds_cfg["path"]
    sr        = ds_cfg.get("sampling_rate", 100)

    train_folds = ds_cfg.get("train_folds", list(range(1, 9)))
    val_fold    = [ds_cfg.get("val_fold",  9)]
    test_fold   = [ds_cfg.get("test_fold", 10)]

    train_ds = PTBXLDataset(data_path, train_folds, sr, augment=True)
    val_ds   = PTBXLDataset(data_path, val_fold,   sr, augment=False)
    test_ds  = PTBXLDataset(data_path, test_fold,  sr, augment=False)

    kwargs = dict(
        batch_size  = tr_cfg["batch_size"],
        num_workers = 4,
        pin_memory  = True,
    )

    train_loader = DataLoader(train_ds, shuffle=True,  **kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **kwargs)

    print(f"[Dataset] Train: {len(train_ds):,}  |  Val: {len(val_ds):,}  |  Test: {len(test_ds):,}")
    return train_loader, val_loader, test_loader


# ── Quick smoke test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import yaml
    with open("../configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    x, y = next(iter(train_loader))
    print(f"Signal shape : {x.shape}")   # (B, 12, 1000)
    print(f"Label shape  : {y.shape}")   # (B, 5)
    print(f"Label example: {y[0]}")
