"""
model.py
--------
Hybrid Deep Learning Architecture for ECG Arrhythmia Classification

Architecture overview (5 distinct blocks):
┌────────────────────────────────────────────────────────────────┐
│  Input  [B, 12 leads, 1000 time-steps @ 100 Hz]               │
├────────────────────────────────────────────────────────────────┤
│  Block 1 ▶ CNN           local morphological feature extractor │
│  Block 2 ▶ BiLSTM        bidirectional long-range dependencies │
│  Block 3 ▶ GRU           efficient gated sequential refinement │
│  Block 4 ▶ Multi-Head    temporal self-attention (focus)       │
│            Attention                                           │
│  Block 5 ▶ Autoencoder   reconstruction + latent regularisation│
├────────────────────────────────────────────────────────────────┤
│  Loss = BCE (classification) + λ · MSE (reconstruction)        │
└────────────────────────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ════════════════════════════════════════════════════════════════════════════
# Block 1 – Convolutional Neural Network
# Rationale: CNNs excel at extracting local, translation-invariant patterns
# from 1-D signals.  Three progressive conv–BN–ReLU–Pool stages reduce the
# sequence length by 8× while learning morphological features (P-waves,
# QRS complexes, T-waves) at multiple scales via different kernel sizes.
# ════════════════════════════════════════════════════════════════════════════

class CNNBlock(nn.Module):
    """
    Three-stage 1-D CNN feature extractor.

    Input  : (B, n_leads=12, T=1000)
    Output : (B, out_channels=64, T//8=125)
    """

    def __init__(self, in_channels: int = 12, out_channels: int = 64,
                 dropout: float = 0.3):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),          # T → T/2
            nn.Dropout(dropout),
        )

        self.stage2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),          # T/2 → T/4
            nn.Dropout(dropout),
        )

        self.stage3 = nn.Sequential(
            nn.Conv1d(64, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),          # T/4 → T/8
        )

        # Residual projection: align channel dim from stage1→stage3 input
        self.residual_proj = nn.Conv1d(32, 64, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)                        # (B, 32, T/2)
        s2 = self.stage2(x)                       # (B, 64, T/4)

        # Skip connection: pool stage1 output to match T/4
        skip = F.max_pool1d(self.residual_proj(x), kernel_size=2)
        s2 = s2 + skip                            # residual add

        out = self.stage3(s2)                     # (B, 64, T/8)
        return out


# ════════════════════════════════════════════════════════════════════════════
# Block 2 – Bidirectional LSTM
# Rationale: ECG rhythms have temporal dependencies that unfold across the
# entire recording.  A BiLSTM processes the sequence in both directions so
# that each time step has full context (past P-wave amplitude informs future
# QRS interpretation and vice-versa).  Layer-Norm stabilises training.
# ════════════════════════════════════════════════════════════════════════════

class BiLSTMBlock(nn.Module):
    """
    Stacked bidirectional LSTM.

    Input  : (B, T, cnn_channels=64)
    Output : (B, T, hidden_size*2=256)
    """

    def __init__(self, input_size: int = 64, hidden_size: int = 128,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.bilstm(x)        # (B, T, 2*H)
        return self.dropout(self.norm(out))


# ════════════════════════════════════════════════════════════════════════════
# Block 3 – Gated Recurrent Unit
# Rationale: After BiLSTM captures broad context, a GRU layer acts as a
# "refinement" stage.  GRUs are computationally lighter than LSTMs (two gates
# vs. three) and often match or exceed LSTM performance on shorter dependency
# tasks.  The combination of LSTM + GRU provides complementary inductive biases.
# ════════════════════════════════════════════════════════════════════════════

class GRUBlock(nn.Module):
    """
    Stacked GRU sequential refinement.

    Input  : (B, T, 256)
    Output : (B, T, hidden_size=128)
    """

    def __init__(self, input_size: int = 256, hidden_size: int = 128,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)           # (B, T, H)
        return self.dropout(self.norm(out))


# ════════════════════════════════════════════════════════════════════════════
# Block 4 – Multi-Head Temporal Self-Attention
# Rationale: RNNs struggle to selectively emphasise clinically important ECG
# segments (e.g., ST elevation regions).  Multi-head self-attention computes
# explicit pairwise similarity scores, allowing the model to attend to any
# time step regardless of distance.  The Transformer-style FFN sub-layer adds
# non-linearity after attention aggregation.
# ════════════════════════════════════════════════════════════════════════════

class TemporalAttentionBlock(nn.Module):
    """
    Multi-head self-attention + Feed-Forward (one Transformer encoder layer).

    Input  : (B, T, d_model=128)
    Output : (B, T, d_model=128),  attention_weights: (B, num_heads, T, T)
    """

    def __init__(self, d_model: int = 128, num_heads: int = 8,
                 ff_expand: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, d_model * ff_expand),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_expand, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor):
        # Self-attention sub-layer with pre-norm
        attn_out, attn_w = self.attn(x, x, x, need_weights=True,
                                     average_attn_weights=False)
        x = self.norm1(x + attn_out)

        # FFN sub-layer
        x = self.norm2(x + self.ffn(x))
        return x, attn_w              # attn_w shape: (B, H, T, T)


# ════════════════════════════════════════════════════════════════════════════
# Block 5 – Variational-style Autoencoder (Sequence-level)
# Rationale: The AE serves three purposes in this pipeline:
#   (a) Compression – distils the 128-dim GRU+Attention representation into a
#       64-dim latent code, acting as an information bottleneck that forces the
#       model to retain only discriminative features.
#   (b) Regularisation – the auxiliary reconstruction loss prevents the shared
#       encoder from collapsing to arbitrary embeddings.
#   (c) Anomaly detection – at inference, unusually high reconstruction MSE can
#       flag pathological segments beyond the 5 trained superclasses.
# ════════════════════════════════════════════════════════════════════════════

class SequenceAutoencoder(nn.Module):
    """
    Per-timestep encoder–decoder autoencoder.

    Input  : (B, T, input_dim=128)
    Output : encoded (B, T, latent_dim=64),
             decoded (B, T, input_dim=128)
    """

    def __init__(self, input_dim: int = 128, latent_dim: int = 64,
                 dropout: float = 0.2):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, latent_dim),
            nn.GELU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, input_dim),
        )

    def forward(self, x: torch.Tensor):
        z   = self.encoder(x)        # (B, T, latent_dim)
        x_r = self.decoder(z)        # (B, T, input_dim)
        return z, x_r


# ════════════════════════════════════════════════════════════════════════════
# Complete Hybrid Model
# ════════════════════════════════════════════════════════════════════════════

class HybridECGModel(nn.Module):
    """
    CNN → BiLSTM → GRU → Temporal Attention → Autoencoder → Classifier

    Supports ablation-study mode: individual blocks can be disabled via flags.

    Parameters
    ----------
    n_leads        : int   – number of ECG leads (12 for PTB-XL)
    cnn_channels   : int   – output feature maps of CNN block
    lstm_hidden    : int   – hidden size of BiLSTM (each direction)
    gru_hidden     : int   – hidden size of GRU
    attn_heads     : int   – number of attention heads
    latent_dim     : int   – autoencoder bottleneck dimension
    n_classes      : int   – number of output labels (5 superclasses)
    dropout        : float – shared dropout rate
    use_bilstm     : bool  – ablation flag
    use_gru        : bool  – ablation flag
    use_attention  : bool  – ablation flag
    use_autoencoder: bool  – ablation flag
    """

    def __init__(self,
                 n_leads:         int   = 12,
                 cnn_channels:    int   = 64,
                 lstm_hidden:     int   = 128,
                 gru_hidden:      int   = 128,
                 attn_heads:      int   = 8,
                 latent_dim:      int   = 64,
                 n_classes:       int   = 5,
                 dropout:         float = 0.3,
                 # ── ablation flags ─────────────────────────────
                 use_bilstm:      bool  = True,
                 use_gru:         bool  = True,
                 use_attention:   bool  = True,
                 use_autoencoder: bool  = True):
        super().__init__()

        self.use_bilstm      = use_bilstm
        self.use_gru         = use_gru
        self.use_attention   = use_attention
        self.use_autoencoder = use_autoencoder

        # ── Block 1: CNN ───────────────────────────────────────────────────
        self.cnn = CNNBlock(in_channels=n_leads,
                            out_channels=cnn_channels,
                            dropout=dropout)

        # Track running feature dimension for subsequent blocks
        feat_dim = cnn_channels   # 64 after CNN

        # ── Block 2: BiLSTM ────────────────────────────────────────────────
        if use_bilstm:
            self.bilstm  = BiLSTMBlock(input_size=feat_dim,
                                       hidden_size=lstm_hidden,
                                       dropout=dropout)
            feat_dim = lstm_hidden * 2   # 256

        # ── Block 3: GRU ───────────────────────────────────────────────────
        if use_gru:
            self.gru = GRUBlock(input_size=feat_dim,
                                hidden_size=gru_hidden,
                                dropout=dropout)
            feat_dim = gru_hidden        # 128

        # ── Block 4: Temporal Attention ────────────────────────────────────
        if use_attention:
            self.attention = TemporalAttentionBlock(
                d_model=feat_dim, num_heads=attn_heads, dropout=0.1)
            # feat_dim unchanged (attention is dimension-preserving)

        # ── Block 5: Sequence Autoencoder ─────────────────────────────────
        if use_autoencoder:
            self.autoencoder = SequenceAutoencoder(
                input_dim=feat_dim, latent_dim=latent_dim, dropout=dropout)
            clf_dim = latent_dim          # 64
        else:
            clf_dim = feat_dim

        # ── Classifier head ────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(clf_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")

    # ── Forward pass ──────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> dict:
        """
        Parameters
        ----------
        x : (B, 12, 1000)  – raw 12-lead ECG (normalised)

        Returns
        -------
        dict with keys:
            logits       – (B, n_classes)  raw classifier scores
            reconstruction – (B, T_seq, feat_dim) or None
            original       – (B, T_seq, feat_dim) target for AE loss or None
            latent         – (B, T_seq, latent_dim) or None
            attn_weights   – (B, heads, T_seq, T_seq) or None
        """
        out = {}

        # Block 1: CNN   →  (B, 64, 125)
        feat = self.cnn(x)

        # Reshape for recurrent / attention blocks: (B, 125, 64)
        feat = feat.permute(0, 2, 1)

        # Block 2: BiLSTM  →  (B, 125, 256)
        if self.use_bilstm:
            feat = self.bilstm(feat)

        # Block 3: GRU  →  (B, 125, 128)
        if self.use_gru:
            feat = self.gru(feat)

        # Block 4: Temporal Attention  →  (B, 125, 128)
        if self.use_attention:
            feat, attn_w = self.attention(feat)
            out["attn_weights"] = attn_w
        else:
            out["attn_weights"] = None

        # Block 5: Autoencoder  →  latent (B, 125, 64), recon (B, 125, 128)
        if self.use_autoencoder:
            out["original"]       = feat.detach()   # reconstruction target
            latent, reconstruction = self.autoencoder(feat)
            out["latent"]         = latent
            out["reconstruction"] = reconstruction
            pooled = latent.mean(dim=1)              # GAP → (B, 64)
        else:
            out["original"]       = None
            out["latent"]         = None
            out["reconstruction"] = None
            pooled = feat.mean(dim=1)                # GAP → (B, feat_dim)

        # Classifier
        out["logits"] = self.classifier(pooled)      # (B, n_classes)
        return out

    # ── Convenience property ──────────────────────────────────────────────

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def describe(self):
        blocks_enabled = []
        blocks_enabled.append("CNN (always on)")
        if self.use_bilstm:    blocks_enabled.append("BiLSTM")
        if self.use_gru:       blocks_enabled.append("GRU")
        if self.use_attention: blocks_enabled.append("Temporal Attention")
        if self.use_autoencoder: blocks_enabled.append("Autoencoder")
        print("Active blocks : " + " → ".join(blocks_enabled))
        print(f"Parameters    : {self.n_parameters:,}")


# ── Quick sanity check ────────────────────────────────────────────────────
if __name__ == "__main__":
    model = HybridECGModel()
    model.describe()

    x = torch.randn(4, 12, 1000)
    out = model(x)
    print(f"logits shape         : {out['logits'].shape}")
    print(f"reconstruction shape : {out['reconstruction'].shape}")
    print(f"latent shape         : {out['latent'].shape}")
    print(f"attn_weights shape   : {out['attn_weights'].shape}")
