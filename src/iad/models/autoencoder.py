"""PyTorch autoencoders over sliding windows.

An autoencoder trained only on normal windows learns to reconstruct normal behaviour well;
the reconstruction error of a window is its anomaly score. Two encoders are provided:

* ``conv_autoencoder``: 1-D convolutions capture local shapes and cross-sensor patterns;
* ``lstm_autoencoder``: a sequence-to-sequence LSTM captures temporal dynamics.

Training is deterministic for a given seed (CPU), uses Adam with early stopping on a
validation split of *normal* windows, and keeps the best epoch's weights.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
from torch import nn

from iad.data.preprocessing import windows_from_segments
from iad.models.base import Detector


class ConvAutoencoder(nn.Module):
    def __init__(self, n_features: int, window: int, latent: int, channels: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(channels, channels // 2, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(channels // 2 * window, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, channels // 2 * window),
            nn.ReLU(),
            nn.Unflatten(1, (channels // 2, window)),
            nn.Conv1d(channels // 2, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(channels, n_features, kernel_size=5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, window, features)
        z = self.encoder(x.transpose(1, 2))
        return self.decoder(z).transpose(1, 2)  # type: ignore[no-any-return]


class LstmAutoencoder(nn.Module):
    def __init__(self, n_features: int, window: int, latent: int, channels: int) -> None:
        super().__init__()
        self.window = window
        self.encoder = nn.LSTM(n_features, channels, batch_first=True)
        self.to_latent = nn.Linear(channels, latent)
        self.decoder = nn.LSTM(latent, channels, batch_first=True)
        self.output = nn.Linear(channels, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(x)
        z = self.to_latent(hidden[-1])
        decoded, _ = self.decoder(z.unsqueeze(1).repeat(1, self.window, 1))
        return self.output(decoded)  # type: ignore[no-any-return]


ARCHITECTURES: dict[str, type[nn.Module]] = {"conv": ConvAutoencoder, "lstm": LstmAutoencoder}


class AutoencoderDetector(Detector):
    architecture = "conv"

    def __init__(
        self,
        window: int,
        seed: int = 42,
        *,
        latent: int = 16,
        channels: int = 32,
        epochs: int = 40,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        patience: int = 5,
        val_fraction: float = 0.15,
        n_features: int | None = None,
    ) -> None:
        super().__init__(window, seed)
        if channels < 2:
            raise ValueError("channels must be at least 2")
        self.latent = latent
        self.channels = channels
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.val_fraction = val_fraction
        self.n_features = n_features
        self.network: nn.Module | None = None

    def _build(self, n_features: int) -> nn.Module:
        self.n_features = n_features
        return ARCHITECTURES[self.architecture](n_features, self.window, self.latent, self.channels)

    def fit(self, train: list[np.ndarray], val: list[np.ndarray]) -> dict[str, Any]:
        torch.manual_seed(self.seed)
        train_w = windows_from_segments(train, self.window).astype(np.float32)
        usable_val = [s for s in val if len(s) >= self.window]
        if usable_val:
            val_w = windows_from_segments(usable_val, self.window).astype(np.float32)
        else:  # no separate validation data: hold out the most recent training windows
            cut = max(1, int(len(train_w) * (1.0 - self.val_fraction)))
            train_w, val_w = train_w[:cut], train_w[cut:]
        network = self._build(train_w.shape[2])
        optimizer = torch.optim.Adam(network.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()
        generator = torch.Generator().manual_seed(self.seed)
        x_train = torch.from_numpy(np.ascontiguousarray(train_w))
        x_val = torch.from_numpy(np.ascontiguousarray(val_w))

        best_loss, best_state, best_epoch, stale = math.inf, None, 0, 0
        history: list[dict[str, float]] = []
        for epoch in range(1, self.epochs + 1):
            network.train()
            order = torch.randperm(len(x_train), generator=generator)
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = x_train[order[start : start + self.batch_size]]
                optimizer.zero_grad()
                loss = loss_fn(network(batch), batch)
                loss.backward()
                optimizer.step()
                total += float(loss.item()) * len(batch)
            train_loss = total / len(x_train)
            val_loss = float(self._errors(network, x_val).mean()) if len(x_val) else train_loss
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            if val_loss < best_loss - 1e-6:
                best_loss, best_state, best_epoch, stale = (
                    val_loss,
                    copy.deepcopy(network.state_dict()),
                    epoch,
                    0,
                )
            else:
                stale += 1
                if stale >= self.patience:
                    break
        assert best_state is not None
        network.load_state_dict(best_state)
        network.eval()
        self.network = network
        self.fitted = True
        return {
            "train_windows": len(x_train),
            "val_windows": len(x_val),
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": best_loss,
            "history": history,
        }

    def _errors(self, network: nn.Module, x: torch.Tensor) -> np.ndarray:
        network.eval()
        out: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x), 4096):
                batch = x[start : start + 4096]
                err = ((network(batch) - batch) ** 2).mean(dim=(1, 2))
                out.append(err.numpy())
        return np.concatenate(out) if out else np.empty(0)

    def score_windows(self, batch: np.ndarray) -> np.ndarray:
        self._require_fitted()
        assert self.network is not None
        if len(batch) == 0:
            return np.empty(0)
        x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32))
        return self._errors(self.network, x).astype(np.float64)

    def params(self) -> dict[str, Any]:
        return {
            "latent": self.latent,
            "channels": self.channels,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "patience": self.patience,
            "val_fraction": self.val_fraction,
            "n_features": self.n_features,
        }

    def save(self, directory: Path) -> list[str]:
        self._require_fitted()
        assert self.network is not None
        torch.save(self.network.state_dict(), directory / "model.pt")
        return ["model.pt"]

    @classmethod
    def load(cls, directory: Path, window: int, params: dict[str, Any]) -> Self:
        detector = cls(window=window, **params)
        if detector.n_features is None:
            raise ValueError("bundle is missing n_features")
        network = detector._build(detector.n_features)
        # weights_only: tensors and primitive containers only, never arbitrary objects.
        state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        network.load_state_dict(state)
        network.eval()
        detector.network = network
        detector.fitted = True
        return detector


class ConvAutoencoderDetector(AutoencoderDetector):
    kind = "conv_autoencoder"
    architecture = "conv"


class LstmAutoencoderDetector(AutoencoderDetector):
    kind = "lstm_autoencoder"
    architecture = "lstm"
