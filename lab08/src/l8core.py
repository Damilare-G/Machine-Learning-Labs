"""Shared code for Lab 8: data, Lab 7 checkpoints, quantizable models, quantization, measurement."""
import copy
import io
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab08"
RES = LAB / "results"
L7 = ROOT / "data" / "lab07"          # Lab 7 checkpoints
OUT = ROOT / "data" / "lab08"         # generated ONNX files (git-ignored)
MEAN, STD = 0.2860, 0.3530
FAKE = os.environ.get("LAB8_FAKE") == "1"


def load_cfg():
    cfg = yaml.safe_load(open(LAB / "config.yaml", encoding="utf-8"))
    cfg["quick"] = bool(cfg.get("quick")) or "--quick" in sys.argv or os.environ.get("LAB8_QUICK") == "1"
    return cfg


def set_seeds(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def ensure_dirs():
    RES.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)


def pick_backend(cfg):
    """fbgemm (Intel/AMD) or qnnpack (ARM / Apple Silicon). Sets torch's quantized engine and returns its name."""
    want = cfg["quant"]["backend"]
    if want == "auto":
        want = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64", "arm") else "fbgemm"
    supported = torch.backends.quantized.supported_engines
    if want not in supported:
        raise RuntimeError(f"quantization backend '{want}' not available; supported here: {supported}")
    torch.backends.quantized.engine = want
    return want


# ---------------------------------------------------------------------------------------- data
def get_data(cfg):
    """Fashion-MNIST in memory: 55k train / 5k val (seeded split) / official 10k test, same normalisation as Labs 3-7."""
    if FAKE:
        g = torch.Generator().manual_seed(0)
        mk = lambda n: (torch.randn(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g))
        return {"train": mk(2000), "val": mk(500), "test": mk(1000)}
    from torchvision import datasets
    tr = datasets.FashionMNIST(root=str(ROOT / "data"), train=True, download=True)
    te = datasets.FashionMNIST(root=str(ROOT / "data"), train=False, download=True)
    prep = lambda d: ((d.float() / 255.0 - MEAN) / STD).unsqueeze(1)
    X, y = prep(tr.data), tr.targets.clone()
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(42))
    a, b = perm[:55000], perm[55000:]
    data = {"train": (X[a], y[a]), "val": (X[b], y[b]), "test": (prep(te.data), te.targets.clone())}
    if cfg["quick"]:
        data = {k: (v[0][:n], v[1][:n]) for (k, v), n in zip(data.items(), (5000, 1000, 2000))}
    return data


# ---------------------------------------------------------------------------------------- float models (Lab 7)
class BigCNN(nn.Module):
    def __init__(self, c1=32, c2=64, c3=128, hidden=144):
        super().__init__()
        self.arch = dict(c1=c1, c2=c2, c3=c3, hidden=hidden)
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1); self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden); self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


class SmallCNN(nn.Module):
    def __init__(self, c1=16, c2=32, hidden=60):
        super().__init__()
        self.arch = dict(c1=c1, c2=c2, hidden=hidden)
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1); self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden); self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


CLASSES = {"BigCNN": BigCNN, "SmallCNN": SmallCNN}
FAKE_ARCH = {"baseline.pt": ("BigCNN", {}), "structured_0.5.pt": ("BigCNN", dict(c1=16, c2=32, c3=64, hidden=144)),
             "student_distilled.pt": ("SmallCNN", {}), "student_plain.pt": ("SmallCNN", {})}


def load_model(filename):
    """Load a Lab 7 checkpoint ({'cls', 'arch', 'state_dict'}) from data/lab07/ as a float eval model."""
    path = L7 / filename
    if not path.exists():
        if FAKE:                                              # smoke tests only: random weights
            cls, arch = FAKE_ARCH.get(filename, ("BigCNN", {}))
            torch.manual_seed(1)
            return CLASSES[cls](**arch).eval()
        raise FileNotFoundError(f"{path} not found. Run Lab 7 first (it writes the checkpoints to data/lab07/).")
    ck = torch.load(path, map_location="cpu")
    m = CLASSES[ck["cls"]](**ck["arch"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


# ---------------------------------------------------------------------------------------- quantizable twins (static PTQ)
class QBig(nn.Module):
    """BigCNN with module-style ReLU/pool and Quant/DeQuant stubs, as eager-mode static quantization requires."""
    def __init__(self, c1, c2, c3, hidden):
        super().__init__()
        Q = torch.ao.quantization
        self.quant, self.dequant = Q.QuantStub(), Q.DeQuantStub()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1); self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1); self.relu2 = nn.ReLU(); self.pool1 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1); self.relu3 = nn.ReLU(); self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden); self.relu4 = nn.ReLU(); self.fc2 = nn.Linear(hidden, 10)

    FUSE = [["conv1", "relu1"], ["conv2", "relu2"], ["conv3", "relu3"], ["fc1", "relu4"]]

    def forward(self, x):
        x = self.quant(x)
        x = self.relu1(self.conv1(x))
        x = self.pool1(self.relu2(self.conv2(x)))
        x = self.pool2(self.relu3(self.conv3(x)))
        x = self.relu4(self.fc1(x.flatten(1)))
        return self.dequant(self.fc2(x))


class QSmall(nn.Module):
    def __init__(self, c1, c2, hidden):
        super().__init__()
        Q = torch.ao.quantization
        self.quant, self.dequant = Q.QuantStub(), Q.DeQuantStub()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1); self.relu1 = nn.ReLU(); self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1); self.relu2 = nn.ReLU(); self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden); self.relu3 = nn.ReLU(); self.fc2 = nn.Linear(hidden, 10)

    FUSE = [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]]

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.fc1(x.flatten(1)))
        return self.dequant(self.fc2(x))


def quantizable_twin(model):
    twin = (QBig if isinstance(model, BigCNN) else QSmall)(**model.arch)
    twin.load_state_dict(model.state_dict())          # same parameter names -> identical weights
    return twin.eval()


# ---------------------------------------------------------------------------------------- quantization
def dynamic_quantize(model):
    """Post-training DYNAMIC quantization: int8 weights for nn.Linear; activations quantized on the fly.
    (Conv2d is not covered by dynamic quantization in PyTorch, so conv layers stay float.)"""
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8)


def static_quantize(model, calib_x, backend, batch=50):
    """Post-training STATIC quantization: fuse conv+relu, insert observers, run calibration data, convert."""
    Q = torch.ao.quantization
    twin = quantizable_twin(copy.deepcopy(model))
    Q.fuse_modules(twin, twin.FUSE, inplace=True)
    twin.qconfig = Q.get_default_qconfig(backend)
    Q.prepare(twin, inplace=True)
    with torch.no_grad():
        for i in range(0, len(calib_x), batch):
            twin(calib_x[i:i + batch])               # observers record activation ranges
    Q.convert(twin, inplace=True)
    return twin.eval()


def calibration_set(data, kind, n, seed):
    """'train' = n random training images (the right way); 'noise' = Gaussian noise; 'one_class' = n images of class 0."""
    g = torch.Generator().manual_seed(seed)
    X, y = data["train"]
    if kind == "train":
        return X[torch.randperm(len(X), generator=g)[:n]]
    if kind == "noise":
        return torch.randn(n, 1, 28, 28, generator=g)
    idx = (y == 0).nonzero().flatten()
    return X[idx[torch.randperm(len(idx), generator=g)[:n]]]


# ---------------------------------------------------------------------------------------- measurement
@torch.no_grad()
def evaluate(model, X, y, bs=1000):
    model.eval()
    correct = 0
    for i in range(0, len(X), bs):
        correct += (model(X[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(X)


@torch.no_grad()
def latency_ms(model, batch, runs, warmup=5):
    model.eval()
    x = torch.randn(batch, 1, 28, 28)
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); model(x); ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000


def state_dict_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue())


def measure(model, name, data, cfg, backend=""):
    lat = cfg["latency"]
    return {"variant": name, "test_acc": round(evaluate(model, *data["test"]), 4),
            "size_KB": round(state_dict_bytes(model) / 1024, 1),
            "latency_b1_ms": round(latency_ms(model, 1, lat["runs_batch1"], lat["warmup"]), 4),
            "latency_b128_ms": round(latency_ms(model, 128, lat["runs_batch128"], lat["warmup"]), 4),
            "backend": backend, "threads": torch.get_num_threads()}


def write_csv(path, rows):
    import csv
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval=""); w.writeheader(); w.writerows(rows)
    print(f"wrote {Path(path).relative_to(ROOT)}")
