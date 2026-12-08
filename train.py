import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from waveform_models import (
    CONFIG,
    METHODS,
    SEEDS,
    fit_cnn,
    output_file,
    read_sample,
    scale_fit,
    transform,
    weights,
)


def load_pure(root):
    waves, classes, batches = [], [], []
    for file in sorted(root.glob("*/complete.json")):
        meta = json.loads(file.read_text(encoding="utf-8-sig"))
        if meta["ddp_fraction"] not in (0, 1):
            continue
        _, data = read_sample(file.parent)
        waves.append(data)
        classes.extend([int(meta["ddp_fraction"])] * len(data))
        batches.extend([int(meta["group"])] * len(data))
    if len(set(batches)) != 3 or any(
        len(set(np.array(classes)[np.array(batches) == b])) != 2 for b in set(batches)
    ):
        raise ValueError(
            "Training requires both pure cell lines in each of three batches"
        )
    return np.concatenate(waves), np.array(classes), np.array(batches)


def fit_lr(features, labels, batches, strength):
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(
        C=strength, max_iter=2000, solver="lbfgs", random_state=CONFIG["inner_seed"]
    )
    model.fit(
        scaler.transform(features), labels, sample_weight=weights(labels, batches)
    )
    return scaler, model


def select_lr(raw, labels, batches, method):
    features = transform(raw, method)
    scores = []
    for strength in CONFIG["lr_C_grid"]:
        inner_scores = []
        for group in np.unique(batches):
            train = batches == group
            scaler, model = fit_lr(
                features[train], labels[train], batches[train], strength
            )
            predicted = model.predict(scaler.transform(features[~train]))
            inner_scores.append(balanced_accuracy_score(labels[~train], predicted))
        scores.append(np.mean(inner_scores))
    strength = CONFIG["lr_C_grid"][np.argmax(scores)]
    scaler, model = fit_lr(features, labels, batches, strength)
    return dict(
        C=strength,
        mean=float(scaler.mean_[0]),
        scale=float(scaler.scale_[0]),
        coef=float(model.coef_[0, 0]),
        intercept=float(model.intercept_[0]),
    )


def select_cnn(raw, labels, batches, method):
    selected = []
    for group in np.unique(batches):
        train = batches == group
        scale = scale_fit(raw[train], method)
        validation = (
            transform(raw[~train], method, scale),
            labels[~train],
            batches[~train],
        )
        _, epoch = fit_cnn(
            transform(raw[train], method, scale),
            labels[train],
            batches[train],
            CONFIG["inner_max_epochs"],
            CONFIG["inner_seed"],
            validation,
        )
        selected.append(epoch)
    epochs = max(CONFIG["minimum_epochs"], int(np.floor(np.mean(selected) + 0.5)))
    scale = scale_fit(raw, method)
    x = transform(raw, method, scale)
    members = [
        fit_cnn(x, labels, batches, epochs, seed)[0].state_dict() for seed in SEEDS
    ]
    return dict(epochs=epochs, scale=scale, members=members)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("events", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    raw, labels, batches = load_pure(args.events)
    for batch in sorted(set(batches), reverse=True):
        train = batches != batch
        for method in args.methods:
            fit = select_lr if method.endswith("_lr") else select_cnn
            state = fit(raw[train], labels[train], batches[train], method)
            state.update(
                method=method,
                test_batch=int(batch),
                train_batches=np.unique(batches[train]).tolist(),
            )
            path = args.models / f"batch_{batch}" / f"{method}.pt"
            with output_file(path, binary=True) as handle:
                torch.save(state, handle)
            print(f"Held-out batch {batch}: {method}", flush=True)


if __name__ == "__main__":
    main()
