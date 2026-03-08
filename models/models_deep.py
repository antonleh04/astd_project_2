"""
models_deep.py — Deep Learning forecasting models (N-BEATS, PatchTST, TFT).

Uses PyTorch directly for maximum compatibility.
Each model has a consistent interface:
    fit_predict(series, horizon, seasonal_period) -> np.array of length `horizon`
"""

import numpy as np
import warnings
import logging
import os

# Suppress verbose output
warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _create_windows(series, input_size, horizon):
    """Create sliding window (X, y) pairs for training."""
    X, y = [], []
    for i in range(len(series) - input_size - horizon + 1):
        X.append(series[i : i + input_size])
        y.append(series[i + input_size : i + input_size + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _normalize(series):
    """Z-score normalisation; returns (normalised, mean, std)."""
    mu = np.mean(series)
    sigma = np.std(series) + 1e-8
    return (series - mu) / sigma, mu, sigma


def _train_model(model, X_train, y_train, epochs=300, lr=1e-3, batch_size=32,
                 patience=20, val_frac=0.15, loss_fn='mse', scheduler='none',
                 grad_clip=None):
    """Generic PyTorch training loop with early stopping.

    Args:
        loss_fn:   'mse' (default) or 'mae'
        scheduler: 'none' (default), 'cosine', or 'plateau'
        grad_clip: if float, clips gradient norm to this value; None = no clipping
    """
    import copy

    model = model.to(DEVICE)

    # Split into train / validation (last val_frac of windows)
    n = len(X_train)
    n_val = max(1, int(n * val_frac))
    X_tr, X_val = X_train[:-n_val], X_train[-n_val:]
    y_tr, y_val = y_train[:-n_val], y_train[-n_val:]

    dataset = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=min(batch_size, len(X_tr)), shuffle=True)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss() if loss_fn == 'mae' else nn.MSELoss()

    if scheduler == 'cosine':
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    elif scheduler == 'plateau':
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, patience=max(1, patience // 2), factor=0.5)
    else:
        sched = None

    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).to(DEVICE)

    best_val_loss = float('inf')
    best_state = None
    wait = 0

    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimiser.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimiser.step()

        # Validation check
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        model.train()

        if sched is not None:
            if scheduler == 'plateau':
                sched.step(val_loss)
            else:
                sched.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)


def _predict_model(model, last_window):
    """Get prediction from a trained model given the last input window."""
    model.eval()
    with torch.no_grad():
        x = torch.tensor(last_window, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        pred = model(x).squeeze(0).cpu().numpy()
    return pred


# ---------------------------------------------------------------------------
# 1. N-BEATS (generic)
# ---------------------------------------------------------------------------
class _NBeatsBlock(nn.Module):
    """Single N-BEATS block with fully connected layers."""

    def __init__(self, input_size, horizon, hidden=512, n_layers=4, dropout=0.0):
        super().__init__()
        layers = [nn.Linear(input_size, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
        self.fc = nn.Sequential(*layers)
        self.backcast = nn.Linear(hidden, input_size)
        self.forecast = nn.Linear(hidden, horizon)

    def forward(self, x):
        h = self.fc(x)
        return self.backcast(h), self.forecast(h)


class _NBeats(nn.Module):
    """N-BEATS: stacked blocks with residual connections."""

    def __init__(self, input_size, horizon, n_blocks=30, hidden=512, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_NBeatsBlock(input_size, horizon, hidden=hidden, n_layers=4, dropout=dropout)
             for _ in range(n_blocks)]
        )

    def forward(self, x):
        residual = x
        forecast = 0
        for block in self.blocks:
            bc, fc = block(residual)
            residual = residual - bc
            forecast = forecast + fc
        return forecast


def _resolve_input_size(series, horizon, seasonal_period, input_multiplier=None):
    sp = max(1, seasonal_period)
    if input_multiplier is not None:
        input_size = horizon * input_multiplier
        if input_size > len(series) - horizon:
            input_size = len(series) - horizon
    else:
        input_size = min(max(2 * horizon, 2 * sp), len(series) - horizon)
    return max(input_size, horizon)


def nbeats_forecast(series, horizon, seasonal_period, input_multiplier=None,
                    n_blocks=30, hidden=512, dropout=0.0,
                    loss_fn='mse', scheduler='none', grad_clip=None):
    """N-BEATS forecasting — generic variant."""
    series = np.asarray(series, dtype=float)
    input_size = _resolve_input_size(series, horizon, seasonal_period, input_multiplier)

    norm_series, mu, sigma = _normalize(series)
    X, y = _create_windows(norm_series, input_size, horizon)

    if len(X) < 3:
        return np.full(horizon, series[-1])

    model = _NBeats(input_size, horizon, n_blocks=n_blocks, hidden=hidden, dropout=dropout)
    _train_model(model, X, y, epochs=300, lr=1e-3, batch_size=128, patience=20,
                 loss_fn=loss_fn, scheduler=scheduler, grad_clip=grad_clip)

    last_window = norm_series[-input_size:]
    pred = _predict_model(model, last_window)
    return pred * sigma + mu


# ---------------------------------------------------------------------------
# 1b. N-BEATS (interpretable) — trend + seasonality stacks with basis functions
# ---------------------------------------------------------------------------
class _NBeatsTrendBlock(nn.Module):
    """N-BEATS trend block: polynomial basis for backcast and forecast."""

    def __init__(self, input_size, horizon, hidden=256, n_layers=4, degree=3):
        super().__init__()
        layers = [nn.Linear(input_size, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.fc = nn.Sequential(*layers)
        self.theta = nn.Linear(hidden, degree + 1, bias=False)

        # Vandermonde basis: t in [-1, 0] for backcast, [0, 1] for forecast
        t_back = torch.linspace(-1, 0, input_size)
        t_fore = torch.linspace(0, 1, horizon)
        back_basis = torch.stack([t_back ** i for i in range(degree + 1)])  # (degree+1, T)
        fore_basis = torch.stack([t_fore ** i for i in range(degree + 1)])  # (degree+1, H)
        self.register_buffer('back_basis', back_basis)
        self.register_buffer('fore_basis', fore_basis)

    def forward(self, x):
        theta = self.theta(self.fc(x))          # (batch, degree+1)
        backcast = theta @ self.back_basis      # (batch, T)
        forecast = theta @ self.fore_basis      # (batch, H)
        return backcast, forecast


class _NBeatsSeasonBlock(nn.Module):
    """N-BEATS seasonality block: Fourier basis for backcast and forecast."""

    def __init__(self, input_size, horizon, hidden=256, n_layers=4, n_harmonics=None):
        super().__init__()
        if n_harmonics is None:
            n_harmonics = max(1, horizon // 2)
        layers = [nn.Linear(input_size, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.fc = nn.Sequential(*layers)
        self.theta = nn.Linear(hidden, 2 * n_harmonics, bias=False)

        # Fourier basis: frequencies k/H, t indexed by position
        k = torch.arange(1, n_harmonics + 1).float()
        t_back = torch.arange(-input_size, 0).float()   # -T, ..., -1
        t_fore = torch.arange(0, horizon).float()        # 0, ..., H-1

        def fourier_basis(t):
            angles = 2 * np.pi * k.unsqueeze(1) * t.unsqueeze(0) / horizon  # (K, len)
            return torch.cat([torch.cos(angles), torch.sin(angles)], dim=0)   # (2K, len)

        self.register_buffer('back_basis', fourier_basis(t_back))
        self.register_buffer('fore_basis', fourier_basis(t_fore))

    def forward(self, x):
        theta = self.theta(self.fc(x))          # (batch, 2K)
        backcast = theta @ self.back_basis      # (batch, T)
        forecast = theta @ self.fore_basis      # (batch, H)
        return backcast, forecast


class _NBeatsInterp(nn.Module):
    """Interpretable N-BEATS: separate trend and seasonality stacks."""

    def __init__(self, input_size, horizon, n_trend_blocks=3, n_season_blocks=3,
                 hidden=256, degree=3, n_harmonics=None):
        super().__init__()
        self.trend_blocks = nn.ModuleList([
            _NBeatsTrendBlock(input_size, horizon, hidden=hidden, degree=degree)
            for _ in range(n_trend_blocks)
        ])
        self.season_blocks = nn.ModuleList([
            _NBeatsSeasonBlock(input_size, horizon, hidden=hidden, n_harmonics=n_harmonics)
            for _ in range(n_season_blocks)
        ])

    def forward(self, x):
        residual = x
        forecast = 0
        for block in self.trend_blocks:
            bc, fc = block(residual)
            residual = residual - bc
            forecast = forecast + fc
        for block in self.season_blocks:
            bc, fc = block(residual)
            residual = residual - bc
            forecast = forecast + fc
        return forecast


def nbeats_interp_forecast(series, horizon, seasonal_period,
                            n_trend_blocks=3, n_season_blocks=3,
                            hidden=256, degree=3, n_harmonics=None,
                            loss_fn='mse', scheduler='none', grad_clip=None):
    """N-BEATS interpretable variant (polynomial trend + Fourier seasonality stacks)."""
    series = np.asarray(series, dtype=float)
    input_size = _resolve_input_size(series, horizon, seasonal_period)

    norm_series, mu, sigma = _normalize(series)
    X, y = _create_windows(norm_series, input_size, horizon)

    if len(X) < 3:
        return np.full(horizon, series[-1])

    model = _NBeatsInterp(input_size, horizon,
                          n_trend_blocks=n_trend_blocks,
                          n_season_blocks=n_season_blocks,
                          hidden=hidden, degree=degree, n_harmonics=n_harmonics)
    _train_model(model, X, y, epochs=300, lr=1e-3, batch_size=128, patience=20,
                 loss_fn=loss_fn, scheduler=scheduler, grad_clip=grad_clip)

    last_window = norm_series[-input_size:]
    pred = _predict_model(model, last_window)
    return pred * sigma + mu


# ---------------------------------------------------------------------------
# Named config variants (generic N-BEATS)
# ---------------------------------------------------------------------------
def nbeats_small_forecast(series, horizon, seasonal_period):
    """N-BEATS with smaller network: n_blocks=10, hidden=256. Less overfitting, faster."""
    return nbeats_forecast(series, horizon, seasonal_period, n_blocks=10, hidden=256)


def nbeats_dropout_forecast(series, horizon, seasonal_period):
    """N-BEATS with dropout=0.1 between FC layers."""
    return nbeats_forecast(series, horizon, seasonal_period, dropout=0.1)


def nbeats_mae_forecast(series, horizon, seasonal_period):
    """N-BEATS trained with MAE loss instead of MSE."""
    return nbeats_forecast(series, horizon, seasonal_period, loss_fn='mae')


def nbeats_cosine_forecast(series, horizon, seasonal_period):
    """N-BEATS with cosine annealing LR scheduler."""
    return nbeats_forecast(series, horizon, seasonal_period, scheduler='cosine')


def nbeats_clipgrad_forecast(series, horizon, seasonal_period):
    """N-BEATS with gradient clipping (norm=1.0)."""
    return nbeats_forecast(series, horizon, seasonal_period, grad_clip=1.0)


def nbeats_best_forecast(series, horizon, seasonal_period):
    """N-BEATS combining: dropout + MAE loss + cosine scheduler + grad clipping."""
    return nbeats_forecast(series, horizon, seasonal_period,
                           dropout=0.1, loss_fn='mae', scheduler='cosine', grad_clip=1.0)


# ---------------------------------------------------------------------------
# N-BEATS Multi-Input Ensemble
# ---------------------------------------------------------------------------
def nbeats_ensemble_forecast(series, horizon, seasonal_period):
    """
    Train N-BEATS with multiple input lengths (as per the paper) and average.
    The paper uses input lengths of 2H, 3H, 4H, 5H, 6H, 7H.
    """
    preds = []
    multipliers = [2, 3, 4, 5, 6, 7]
    valid_multipliers = [m for m in multipliers if m * horizon <= len(series) - horizon]

    # If series is too short, just fall back to whatever fits
    if not valid_multipliers:
        valid_multipliers = [min(multipliers)]

    for m in valid_multipliers:
        # Set seeds for reproducibility
        torch.manual_seed(m * 42 + 7)
        np.random.seed(m * 42 + 7)
        pred = nbeats_forecast(series, horizon, seasonal_period, input_multiplier=m)
        preds.append(pred)

    return np.mean(preds, axis=0)


# ---------------------------------------------------------------------------
# 2. PatchTST
# ---------------------------------------------------------------------------
class _PatchTST(nn.Module):
    """
    Simplified PatchTST: splits input into patches, embeds them,
    and uses a Transformer encoder to produce the forecast.
    """

    def __init__(self, input_size, horizon, patch_len=8, d_model=32, n_heads=2, n_layers=2):
        super().__init__()
        self.patch_len = patch_len
        n_patches = input_size // patch_len
        self.n_patches = n_patches
        self.input_size = input_size

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(n_patches * d_model, horizon)

    def forward(self, x):
        # x: (batch, input_size)
        # Truncate to fit patches evenly
        usable = self.n_patches * self.patch_len
        x = x[:, -usable:]
        # (batch, n_patches, patch_len)
        x = x.unfold(1, self.patch_len, self.patch_len)
        x = self.patch_embed(x) + self.pos_embed
        x = self.encoder(x)
        x = x.reshape(x.size(0), -1)
        return self.head(x)


def patchtst_forecast(series, horizon, seasonal_period):
    """PatchTST forecasting."""
    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)
    input_size = min(max(2 * horizon, 2 * sp), len(series) - horizon)
    input_size = max(input_size, horizon)

    # Make input_size divisible by patch_len
    patch_len = min(8, max(4, input_size // 4))
    input_size = (input_size // patch_len) * patch_len
    if input_size < patch_len:
        input_size = patch_len

    norm_series, mu, sigma = _normalize(series)
    X, y = _create_windows(norm_series, input_size, horizon)

    if len(X) < 3:
        return np.full(horizon, series[-1])

    model = _PatchTST(input_size, horizon, patch_len=patch_len, d_model=32, n_heads=2, n_layers=2)
    _train_model(model, X, y, epochs=200, lr=1e-3)

    last_window = norm_series[-input_size:]
    pred = _predict_model(model, last_window)
    return pred * sigma + mu


# ---------------------------------------------------------------------------
# 3. Temporal Fusion Transformer (TFT) — simplified
# ---------------------------------------------------------------------------
class _TFT(nn.Module):
    """
    Simplified TFT: uses gated residual networks and multi-head attention
    over the input sequence to produce the forecast.
    """

    def __init__(self, input_size, horizon, hidden=64, n_heads=2):
        super().__init__()
        self.input_proj = nn.Linear(1, hidden)
        self.pos_embed = nn.Parameter(torch.randn(1, input_size, hidden) * 0.02)

        # Gated residual network
        self.grn_fc1 = nn.Linear(hidden, hidden)
        self.grn_fc2 = nn.Linear(hidden, hidden)
        self.grn_gate = nn.Linear(hidden, hidden)
        self.grn_norm = nn.LayerNorm(hidden)

        # Multi-head attention
        self.attention = nn.MultiheadAttention(hidden, n_heads, dropout=0.1, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden)

        # Output
        self.head = nn.Sequential(
            nn.Linear(input_size * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x):
        # x: (batch, input_size)
        x = x.unsqueeze(-1)  # (batch, input_size, 1)
        x = self.input_proj(x) + self.pos_embed

        # Gated residual network
        residual = x
        x = torch.relu(self.grn_fc1(x))
        x = self.grn_fc2(x)
        gate = torch.sigmoid(self.grn_gate(residual))
        x = self.grn_norm(gate * x + residual)

        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.attn_norm(x + attn_out)

        # Flatten and project
        x = x.reshape(x.size(0), -1)
        return self.head(x)


def tft_forecast(series, horizon, seasonal_period):
    """TFT forecasting."""
    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)
    input_size = min(max(2 * horizon, 2 * sp), len(series) - horizon)
    input_size = max(input_size, horizon)

    norm_series, mu, sigma = _normalize(series)
    X, y = _create_windows(norm_series, input_size, horizon)

    if len(X) < 3:
        return np.full(horizon, series[-1])

    model = _TFT(input_size, horizon, hidden=48, n_heads=2)
    _train_model(model, X, y, epochs=200, lr=1e-3)

    last_window = norm_series[-input_size:]
    pred = _predict_model(model, last_window)
    return pred * sigma + mu


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
DEEP_MODELS = {
    "NBEATS": nbeats_forecast,
    "NBEATS_Ens": nbeats_ensemble_forecast,
    "PatchTST": patchtst_forecast,
    "TFT": tft_forecast,
}

NBEATS_VERSIONS = {
    # Baseline
    "NBEATS":          nbeats_forecast,           # vanilla: 30 blocks, hidden=512, MSE
    "NBEATS_Ens":      nbeats_ensemble_forecast,  # ensemble over input lengths 2H–7H
    # Architecture
    "NBEATS_Small":    nbeats_small_forecast,     # 10 blocks, hidden=256
    "NBEATS_Interp":   nbeats_interp_forecast,    # interpretable: polynomial + Fourier stacks
    # Regularisation
    "NBEATS_Dropout":  nbeats_dropout_forecast,   # dropout=0.1
    "NBEATS_ClipGrad": nbeats_clipgrad_forecast,  # grad clip norm=1.0
    # Loss / optimiser
    "NBEATS_MAE":      nbeats_mae_forecast,       # MAE loss
    "NBEATS_Cosine":   nbeats_cosine_forecast,    # cosine LR annealing
    # Combined
    "NBEATS_Best":     nbeats_best_forecast,      # dropout + MAE + cosine + clip
}


if __name__ == "__main__":
    # Quick test with synthetic seasonal data
    np.random.seed(42)
    torch.manual_seed(42)
    t = np.arange(100)
    test_series = 100 + 2 * t + 10 * np.sin(2 * np.pi * t / 12) + np.random.randn(100) * 3

    horizon = 12
    sp = 12

    print("Testing deep learning models on synthetic data:")
    print(f"  Series length: {len(test_series)}, horizon: {horizon}, sp: {sp}")
    print()

    for name, model_fn in NBEATS_VERSIONS.items():
        try:
            pred = model_fn(test_series, horizon, sp)
            print(f"  {name:20s}: {pred[:5]}...")
        except Exception as e:
            import traceback
            print(f"  {name:20s}: FAILED — {e}")
            traceback.print_exc()
