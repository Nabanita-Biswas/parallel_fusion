import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Prepare BrainGNN raw files from a shared ABIDE bundle")
    parser.add_argument("--bundle_path", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    bundle = np.load(args.bundle_path, allow_pickle=True).item()
    corr = bundle["corr"].astype(np.float32)
    labels = bundle["label"].astype(np.int64)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx, (sample_corr, label) in enumerate(zip(corr, labels)):
        np.savez(
            output_dir / f"{idx:04d}.npz",
            corr=sample_corr,
            # BrainGNN expects a partial-correlation-like matrix for sparse edges.
            # Reusing the correlation matrix keeps the local rerun aligned to the provided atlas.
            pcorr=sample_corr,
            label=int(label),
        )


if __name__ == "__main__":
    main()
