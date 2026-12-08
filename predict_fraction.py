import argparse
import csv
from pathlib import Path

import torch

from waveform_models import METHODS, load_scorer, output_file, read_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("mixtures", nargs="+", type=Path)
    parser.add_argument("--skov3", required=True, type=Path)
    parser.add_argument("--ddp", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    skov3, parental = read_sample(args.skov3)
    ddp, resistant = read_sample(args.ddp)
    batch = skov3["group"]
    if ddp["group"] != batch or (skov3["ddp_fraction"], ddp["ddp_fraction"]) != (0, 1):
        parser.error(
            "Use separate pure SKOV3 and SKOV3-DDP references from the same target batch"
        )
    score = load_scorer(args.models, batch, args.method)
    mu0 = score(parental).mean()
    mu1 = score(resistant).mean()
    if abs(mu1 - mu0) < 1e-8:
        raise ValueError("Pure-reference scores are too close for PACC")
    with output_file(args.output) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample",
                "batch",
                "events",
                "mu0",
                "mu1",
                "mean_score",
                "estimated_fraction",
            ]
        )
        for folder in args.mixtures:
            meta, waves = read_sample(folder)
            if meta["group"] != batch:
                parser.error(
                    f"Mixture and references must belong to the same target batch: {folder}"
                )
            if folder.resolve() in (args.skov3.resolve(), args.ddp.resolve()):
                parser.error("A reference sample cannot also be the mixture")
            mean_score = score(waves).mean()
            fraction = (mean_score - mu0) / (mu1 - mu0)
            writer.writerow(
                [folder.name, batch, len(waves), mu0, mu1, mean_score, fraction]
            )


if __name__ == "__main__":
    main()
