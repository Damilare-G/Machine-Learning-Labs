"""Project data pipeline (Lab 4 approach) for Fashion-MNIST: ingest -> validate -> split BEFORE any statistics ->
normalise with TRAIN-ONLY statistics -> SHA256 manifest. One command:  python project/src/data_pipeline.py
Adapt DATASET-specific parts if your project uses another dataset."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "project" / "results"
SEED = 42


def sha256_tensor(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def load_and_split():
    tr = datasets.FashionMNIST(root=str(ROOT / "data"), train=True, download=True)
    te = datasets.FashionMNIST(root=str(ROOT / "data"), train=False, download=True)
    X, y, Xte, yte = tr.data, tr.targets, te.data, te.targets
    report = {"train_pool_shape": list(X.shape), "test_shape": list(Xte.shape), "dtype": str(X.dtype),
              "pixel_min": int(X.min()), "pixel_max": int(X.max()), "labels": sorted(set(y.tolist())),
              "class_counts_train_pool": torch.bincount(y).tolist()}
    assert X.shape == (60000, 28, 28) and Xte.shape == (10000, 28, 28), "unexpected shape"
    assert report["pixel_min"] >= 0 and report["pixel_max"] <= 255, "pixel out of range"
    assert report["labels"] == list(range(10)), "unexpected labels"
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(SEED))
    a, b = perm[:55000], perm[55000:]
    return (X[a], y[a]), (X[b], y[b]), (Xte, yte), report


def normalise(x, mean, std):
    return ((x.float() / 255.0 - mean) / std).unsqueeze(1)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    (Xtr, ytr), (Xva, yva), (Xte, yte), report = load_and_split()
    mean, std = float((Xtr.float() / 255).mean()), float((Xtr.float() / 255).std())   # TRAIN ONLY: no leakage
    manifest = {"seed": SEED, "split": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
                "normalisation": {"mean": mean, "std": std, "fitted_on": "train split only"}, "validation": report,
                "sha256_raw_train": sha256_tensor(Xtr, ytr), "sha256_raw_val": sha256_tensor(Xva, yva),
                "sha256_raw_test": sha256_tensor(Xte, yte),
                "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}}
    (RES / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
