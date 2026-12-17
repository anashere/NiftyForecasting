import copy
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, ClassifierMixin


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_sequences(X_2d: np.ndarray, y_1d: np.ndarray | None, seq_len: int = 10):
    """Creates rolling (samples, seq_len, features) windows without look-ahead leakage."""
    X_seq, y_seq = [], []
    for i in range(seq_len - 1, len(X_2d)):
        X_seq.append(X_2d[i - seq_len + 1 : i + 1])
        if y_1d is not None:
            y_seq.append(y_1d[i])
    X_arr = np.array(X_seq, dtype=np.float32)
    y_arr = np.array(y_seq, dtype=np.float32) if y_1d is not None else None
    return X_arr, y_arr


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class CausalConvBlock(nn.Module):
    """Residual dilated causal 1D convolution block for TCN."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=self.pad, dilation=dilation)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=self.pad, dilation=dilation)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        # x: (batch, channels, seq_len)
        res = self.downsample(x)
        out = self.conv1(x)
        out = out[:, :, : -self.pad] if self.pad > 0 else out
        out = self.drop1(self.act1(out))

        out = self.conv2(out)
        out = out[:, :, : -self.pad] if self.pad > 0 else out
        out = self.drop2(self.act2(out))
        return out + res


class TemporalAttention(nn.Module):
    """Computes learned attention weights over time steps."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, seq_out):
        # seq_out: (batch, seq_len, hidden_dim)
        weights = torch.softmax(self.attn(seq_out), dim=1)
        context = torch.sum(weights * seq_out, dim=1)
        return context


class DeepSequenceNet(nn.Module):
    def __init__(self, input_dim: int, arch: str = "lstm", hidden_dim: int = 32, dropout: float = 0.35):
        super().__init__()
        self.arch = arch.lower()

        if self.arch == "lstm":
            self.rnn = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
            out_dim = hidden_dim

        elif self.arch == "gru":
            self.rnn = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
            out_dim = hidden_dim

        elif self.arch == "bilstm_attn":
            self.rnn = nn.LSTM(
                input_dim, hidden_dim // 2, num_layers=1, batch_first=True, bidirectional=True
            )
            self.attn = TemporalAttention(hidden_dim)
            out_dim = hidden_dim

        elif self.arch == "cnn_bigru":
            self.conv = nn.Sequential(
                nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.rnn = nn.GRU(
                hidden_dim, hidden_dim // 2, num_layers=1, batch_first=True, bidirectional=True
            )
            out_dim = hidden_dim

        elif self.arch == "tcn":
            self.tcn = nn.Sequential(
                CausalConvBlock(input_dim, hidden_dim, kernel_size=3, dilation=1, dropout=dropout),
                CausalConvBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=2, dropout=dropout),
                CausalConvBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=4, dropout=dropout),
            )
            out_dim = hidden_dim

        elif self.arch == "transformer":
            self.input_proj = nn.Linear(input_dim, hidden_dim)
            self.pos_enc = PositionalEncoding(hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
            out_dim = hidden_dim

        else:
            raise ValueError(f"Unsupported architecture: {arch}")

        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 1),
        )

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        if self.arch in ("lstm", "gru"):
            out, _ = self.rnn(x)
            feat = out[:, -1, :]
        elif self.arch == "bilstm_attn":
            out, _ = self.rnn(x)
            feat = self.attn(out)
        elif self.arch == "cnn_bigru":
            c = self.conv(x.transpose(1, 2)).transpose(1, 2)
            out, _ = self.rnn(c)
            feat = out[:, -1, :]
        elif self.arch == "tcn":
            c = self.tcn(x.transpose(1, 2))
            feat = c[:, :, -1]
        elif self.arch == "transformer":
            h = self.pos_enc(self.input_proj(x))
            out = self.transformer(h)
            feat = out[:, -1, :]
        return self.head(feat).squeeze(-1)


class TorchSequenceClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-learn compatible wrapper for deep sequence architectures."""

    def __init__(
        self,
        arch: str = "lstm",
        seq_len: int = 10,
        hidden_dim: int = 32,
        dropout: float = 0.35,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        epochs: int = 45,
        batch_size: int = 32,
        random_state: int = 42,
    ):
        self.arch = arch
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        set_seed(self.random_state)
        self.scaler = StandardScaler()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.array([0, 1])

        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32)

        X_scaled = self.scaler.fit_transform(X_np)
        X_seq, y_seq = build_sequences(X_scaled, y_np, self.seq_len)

        val_split = int(len(X_seq) * 0.85)
        X_tr, y_tr = X_seq[:val_split], y_seq[:val_split]
        X_va, y_va = X_seq[val_split:], y_seq[val_split:]

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
            batch_size=self.batch_size,
            shuffle=False,
        )

        self.model = DeepSequenceNet(
            input_dim=X_np.shape[1],
            arch=self.arch,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        criterion = nn.BCEWithLogitsLoss()

        best_val_loss = float("inf")
        best_weights = copy.deepcopy(self.model.state_dict())

        X_va_t = torch.tensor(X_va, device=self.device)
        y_va_t = torch.tensor(y_va, device=self.device)

        for _ in range(self.epochs):
            self.model.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_loss = criterion(self.model(X_va_t), y_va_t).item()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = copy.deepcopy(self.model.state_dict())

        self.model.load_state_dict(best_weights)
        return self

    def predict_proba(self, X):
        X_np = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler.transform(X_np)

        pad = np.repeat(X_scaled[[0]], self.seq_len - 1, axis=0)
        X_padded = np.vstack([pad, X_scaled])
        X_seq, _ = build_sequences(X_padded, None, self.seq_len)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(X_seq, device=self.device))
            probs_up = torch.sigmoid(logits).cpu().numpy()

        return np.column_stack([1.0 - probs_up, probs_up])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)