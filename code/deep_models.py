import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_sequences(X_2d: np.ndarray, y_1d: np.ndarray | None, seq_len: int = 10):
    """Creates rolling (samples, seq_len, features) windows without future leakage."""
    X_seq, y_seq = [], []
    for i in range(seq_len - 1, len(X_2d)):
        X_seq.append(X_2d[i - seq_len + 1 : i + 1])
        if y_1d is not None:
            y_seq.append(y_1d[i])
    X_arr = np.array(X_seq, dtype=np.float32)
    y_arr = np.array(y_seq, dtype=np.float32) if y_1d is not None else None
    return X_arr, y_arr


class SequenceNet(nn.Module):
    def __init__(self, input_dim: int, arch: str = "lstm", hidden_dim: int = 32, dropout: float = 0.35):
        super().__init__()
        self.arch = arch.lower()

        if self.arch == "lstm":
            self.rnn = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
            out_dim = hidden_dim
        elif self.arch == "gru":
            self.rnn = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
            out_dim = hidden_dim
        elif self.arch == "cnn_bigru":
            self.conv = nn.Sequential(
                nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.rnn = nn.GRU(hidden_dim, hidden_dim // 2, num_layers=1, batch_first=True, bidirectional=True)
            out_dim = hidden_dim
        else:
            raise ValueError(f"Unsupported architecture: {arch}")

        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 1)
        )

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        if self.arch == "cnn_bigru":
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.rnn(x)
        last_step = out[:, -1, :]
        return self.head(last_step).squeeze(-1)


class TorchSequenceClassifier:
    """Scikit-learn compatible wrapper for LSTM, GRU, and CNN-BiGRU."""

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
        self.scaler = StandardScaler()
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X, y):
        set_seed(self.random_state)
        X_np = np.asarray(X, dtype=np.float32)
        y_np = np.asarray(y, dtype=np.float32)

        # Fit scaler strictly on training rows
        X_scaled = self.scaler.fit_transform(X_np)
        X_seq, y_seq = build_sequences(X_scaled, y_np, self.seq_len)

        # Chronological 85/15 internal validation split for early stopping
        val_split = int(len(X_seq) * 0.85)
        X_tr, y_tr = X_seq[:val_split], y_seq[:val_split]
        X_va, y_va = X_seq[val_split:], y_seq[val_split:]

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
            batch_size=self.batch_size,
            shuffle=False,  # Keep temporal order
        )

        self.model = SequenceNet(
            input_dim=X_np.shape[1],
            arch=self.arch,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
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

        # Pad the first (seq_len - 1) rows using the earliest available row so output length matches len(X)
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