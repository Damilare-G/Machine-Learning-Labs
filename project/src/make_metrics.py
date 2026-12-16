"""Evaluate the project's trained baseline and write project/metrics.json (accuracy, params, size, latency, config).
Default baseline = the Lab 7 baseline checkpoint. Point CHECKPOINT at your own model if the project baseline differs.
Run:  python project/src/make_metrics.py"""
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab08" / "src"))
import l8core                                            # noqa: E402  (reuses data loading + model classes)

CHECKPOINT = "baseline.pt"        # file name inside data/lab07/
DATASET = "Fashion-MNIST"


def main():
    cfg = l8core.load_cfg()
    l8core.set_seeds(cfg["seed"])
    data = l8core.get_data(cfg)
    model = l8core.load_model(CHECKPOINT)
    x = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        ts = []
        for _ in range(100):
            t0 = time.perf_counter(); model(x); ts.append(time.perf_counter() - t0)
    X, y = data["test"]
    with torch.no_grad():
        preds = torch.cat([model(X[i:i + 1000]).argmax(1) for i in range(0, len(X), 1000)])
    per_class = [float((preds[y == c] == c).float().mean()) for c in range(10)]
    metrics = {"dataset": DATASET, "model": type(model).__name__, "checkpoint": CHECKPOINT, "seed": cfg["seed"],
               "test_accuracy": round(float((preds == y).float().mean()), 4),
               "per_class_accuracy": [round(v, 4) for v in per_class],
               "parameters": sum(p.numel() for p in model.parameters()),
               "model_size_KB": round(l8core.state_dict_bytes(model) / 1024, 1),
               "latency_ms_batch1_median_of_100": round(statistics.median(ts) * 1000, 4),
               "constraints": {"latency_ms_max": 50, "size_MB_max": 5},
               "python": platform.python_version(), "torch": torch.__version__}
    out = ROOT / "project" / "metrics.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
