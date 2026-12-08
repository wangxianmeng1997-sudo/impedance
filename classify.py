import argparse
import csv
from pathlib import Path

import torch

from waveform_models import METHODS, load_scorer, output_file, read_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    scorers = {}
    with output_file(args.output) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["sample", "batch", "event", "probability_SKOV3_DDP", "predicted_class"]
        )
        for sample in args.samples:
            meta, waves = read_sample(sample)
            batch = meta["group"]
            if batch not in scorers:
                scorers[batch] = load_scorer(args.models, batch, args.method)
            for index, score in enumerate(scorers[batch](waves), start=1):
                writer.writerow(
                    [
                        sample.name,
                        batch,
                        index,
                        score,
                        "SKOV3-DDP" if score >= 0.5 else "SKOV3",
                    ]
                )


if __name__ == "__main__":
    main()
