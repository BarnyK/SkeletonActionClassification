from __future__ import annotations

import argparse
import os.path
from typing import Sequence

import numpy as np
import torch

from procedures.config import GeneralConfig

_REQUIRED_KEYS = {"config", "results", "labels", "real_labels", "names", "top1", "top5"}


def ensemble_results(
    files: Sequence[str],
    weights: Sequence[float] | None = None,
    use_softmax: bool = False,
) -> tuple[float, float]:
    if not files:
        raise ValueError("At least one results file is required for ensembling")
    if weights is not None and len(weights) != len(files):
        raise ValueError(f"weights length ({len(weights)}) must match files length ({len(files)})")

    all_data = []
    ref_labels = None
    ref_names = None

    for file in files:
        if not os.path.isfile(file):
            raise FileNotFoundError(f"{file} does not exist")
        data = torch.load(file, map_location="cpu")
        if not _REQUIRED_KEYS.issubset(data.keys()):
            missing = _REQUIRED_KEYS - set(data.keys())
            raise KeyError(f"Loaded keys mismatch in {file}; missing: {sorted(missing)}")
        if ref_labels is None:
            ref_labels = list(data["labels"])
            ref_names = list(data["names"])
        else:
            if list(data["labels"]) != ref_labels or list(data["names"]) != ref_names:
                raise ValueError(f"Sample alignment mismatch between {files[0]} and {file}")

        data["config"] = GeneralConfig.from_yaml(data["config"])
        print(f"{file:30}\t{data['top1']:<8.4f}{data['config'].features}")
        all_data.append(data)

    w = np.ones(len(all_data), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    stacked = np.stack([np.asarray(x["results"], dtype=np.float32) for x in all_data], axis=0)
    if use_softmax:
        shifted = stacked - stacked.max(axis=-1, keepdims=True)
        exp_s = np.exp(shifted)
        stacked = exp_s / exp_s.sum(axis=-1, keepdims=True)

    combined = np.tensordot(w, stacked, axes=([0], [0]))
    labels_arr = np.asarray(ref_labels)

    top1 = float(np.mean(np.argmax(combined, axis=1) == labels_arr))
    k = min(5, combined.shape[1])
    top5_preds = np.argpartition(combined, -k, axis=1)[:, -k:]
    top5 = float(np.mean((top5_preds == labels_arr[:, np.newaxis]).any(axis=1)))

    print(f"Ensemble Top-1 accuracy: {top1:.4f}")
    print(f"Ensemble Top-5 accuracy: {top5:.4f}")
    return top1, top5


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble saved evaluation results.pkl files.")
    parser.add_argument("files", nargs="+", help="Paths to results.pkl files to ensemble.")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional per-file weights.")
    parser.add_argument("--softmax", action="store_true", help="Apply softmax before combining logits.")
    args = parser.parse_args()
    ensemble_results(args.files, weights=args.weights, use_softmax=args.softmax)


if __name__ == "__main__":
    main()
