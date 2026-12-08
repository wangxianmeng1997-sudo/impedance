import json
import os
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def read_sample(folder):
    meta = json.loads((folder / "complete.json").read_text(encoding="utf-8-sig"))
    with np.load(folder / "recovery_waveforms256.npz", allow_pickle=False) as archive:
        if archive["channel_names"].tolist() != ["500k_R", "5M_R"]:
            raise ValueError(f"Unexpected channel order: {folder}")
        waves = archive["waveforms_V"].astype(np.float32)
    if waves.shape != (meta["events"], 2, 256) or not len(waves):
        raise ValueError(f"Expected nonempty dual-frequency events: {folder}")
    if not np.isfinite(waves).all() or np.any(np.ptp(waves, axis=2) <= 0):
        raise ValueError(f"Invalid waveform: {folder}")
    return meta, waves


@contextmanager
def output_file(path, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else dict(encoding="utf-8", newline="")
    handle = NamedTemporaryFile(
        dir=path.parent, delete=False, mode="wb" if binary else "w", **options
    )
    try:
        with handle:
            yield handle
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def load_scorer(models, batch, method):
    state = torch.load(
        models / f"batch_{batch}" / f"{method}.pt",
        map_location="cpu",
        weights_only=True,
    )
    if (
        state["method"] != method
        or state["test_batch"] != batch
        or batch in state["train_batches"]
    ):
        raise ValueError(
            "Checkpoint does not match requested method and held-out batch"
        )
    if method.endswith("_lr"):

        def score(waves):
            x = transform(waves, method)[:, 0]
            return expit(
                ((x - state["mean"]) / state["scale"]) * state["coef"]
                + state["intercept"]
            )

        return score
    members = []
    if len(state["members"]) != 2:
        raise ValueError("Expected two CNN ensemble members")
    for weights_dict in state["members"]:
        model = WaveCNN(2 if method.endswith("_dual") else 1)
        model.load_state_dict(weights_dict)
        members.append(model)

    def score(waves):
        x = transform(waves, method, state["scale"])
        return np.mean([cnn_predict(member, x) for member in members], axis=0)

    return score


METHODS = [
    "p2p_lr",
    "opacity_lr",
    "cnn_amplitude_single",
    "cnn_amplitude_dual",
    "cnn_normalized_single",
    "cnn_normalized_dual",
]
SEEDS = [20261217, 20261218]
CONFIG = dict(
    learning_rate=0.001,
    weight_decay=0.0001,
    batch_size=128,
    minimum_epochs=8,
    patience=10,
    inner_max_epochs=60,
    inner_seed=20261118,
    lr_C_grid=[0.01, 0.1, 1, 10, 100],
)


def seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def weights(y, b):
    w = np.zeros(len(y), dtype=np.float32)
    for g in np.unique(b):
        for c in (0, 1):
            ix = (b == g) & (y == c)
            assert ix.any()
            w[ix] = 1 / ix.sum()
    return w / w.mean()


class WaveCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 16, 9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 48, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(384, 48),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def baseline(x):
    x = x.copy().astype(np.float32)
    x -= np.median(
        np.concatenate([x[:, :, :13], x[:, :, -13:]], axis=2), axis=2, keepdims=True
    )
    return x


def transform(raw, method, scale=None):
    if method == "p2p_lr":
        return np.ptp(raw[:, 0, :], axis=1)[:, None].astype(float)
    if method == "opacity_lr":
        amplitudes = np.ptp(raw, axis=2).astype(float)
        return (amplitudes[:, 1] / amplitudes[:, 0])[:, None]
    channels = (
        [0, 1] if method in ("cnn_normalized_dual", "cnn_amplitude_dual") else [0]
    )
    x = baseline(raw[:, channels, :])
    if method in ("cnn_amplitude_single", "cnn_amplitude_dual"):
        assert scale is not None and scale > 0
        return (x / scale).astype(np.float32)
    scales = np.percentile(abs(x), 99, axis=2, keepdims=True)
    return np.clip(x / np.maximum(scales, 1e-12), -1.5, 1.5).astype(np.float32)


def scale_fit(raw, method):
    channels = [0, 1] if method == "cnn_amplitude_dual" else [0]
    return (
        float(np.percentile(abs(baseline(raw[:, channels, :])), 99))
        if method in ("cnn_amplitude_single", "cnn_amplitude_dual")
        else None
    )


def cnn_predict(model, x):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            out.extend(torch.sigmoid(model(torch.from_numpy(x[i : i + 512]))).numpy())
    return np.array(out, dtype=float)


def fit_cnn(x, y, b, epochs, s, validation=None):
    seed(s)
    model = WaveCNN(x.shape[1])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    dl = DataLoader(
        TensorDataset(
            torch.from_numpy(x),
            torch.from_numpy(y.astype(np.float32)),
            torch.from_numpy(weights(y, b)),
        ),
        batch_size=128,
        shuffle=True,
    )
    best = np.inf
    best_epoch = 8
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for (xx, yy, ww) in dl:
            optimizer.zero_grad()
            loss = (
                nn.functional.binary_cross_entropy_with_logits(
                    model(xx), yy, reduction="none"
                )
                * ww
            ).mean()
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        if validation is not None:
            (vx, vy, vb) = validation
            pr = np.clip(cnn_predict(model, vx), 1e-06, 1 - 1e-06)
            val = float(
                np.average(
                    -(vy * np.log(pr) + (1 - vy) * np.log(1 - pr)),
                    weights=weights(vy, vb),
                )
            )
            if val < best - 0.0001:
                best = val
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
            if epoch >= 8 and stale >= 10:
                break
    return (model, max(8, best_epoch))
