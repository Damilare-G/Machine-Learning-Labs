"""Shared code for Lab 7: data, models, training, evaluation, latency, size, MACs, helpers."""
import csv
import gzip
import io
import os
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
LAB = ROOT / "lab07"
RES = LAB / "results"
MODELS = ROOT / "data" / "lab07"          # model checkpoints live in the git-ignored data/ folder
MEAN, STD = 0.2860, 0.3530


# ----------------------------------------------------------------------------- config / seeds
def load_cfg():
    cfg = yaml.safe_load(open(LAB / "config.yaml", encoding="utf-8"))
    quick = bool(cfg.get("quick")) or os.environ.get("LAB7_QUICK") == "1" or "--quick" in sys.argv
    cfg["quick"] = quick
    if quick:                                  # smoke-test settings (NOT for final results)
        cfg["baseline"]["epochs"] = 1
        cfg["pruning"]["finetune_epochs"] = 1
        cfg["distillation"]["student_epochs"] = 2
        cfg["distillation"]["seeds"] = cfg["distillation"]["seeds"][:1]
        cfg["energy"]["batches"] = 10
    return cfg


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dirs():
    RES.mkdir(exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- data (kept in memory)
def get_data(cfg):
    """Fashion-MNIST as in-memory tensors: 55k train / 5k val (seeded split of the official train set) / 10k test.
    Same normalisation as ToTensor()+Normalize((0.2860,),(0.3530,)). LAB7_FAKE=1 -> random tensors (smoke test)."""
    if os.environ.get("LAB7_FAKE") == "1":
        g = torch.Generator().manual_seed(0)
        mk = lambda n: (torch.randn(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g))
        return {"train": mk(2000), "val": mk(500), "test": mk(1000)}
    from torchvision import datasets
    root = str(ROOT / "data")
    tr = datasets.FashionMNIST(root=root, train=True, download=True)
    te = datasets.FashionMNIST(root=root, train=False, download=True)
    prep = lambda d: ((d.float() / 255.0 - MEAN) / STD).unsqueeze(1)
    X, y = prep(tr.data), tr.targets.clone()
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(42))
    a, b = perm[:55000], perm[55000:]
    data = {"train": (X[a], y[a]), "val": (X[b], y[b]), "test": (prep(te.data), te.targets.clone())}
    if cfg["quick"]:
        data = {k: (v[0][:n], v[1][:n]) for (k, v), n in zip(data.items(), (5000, 1000, 2000))}
    return data


def iter_batches(X, y, bs, shuffle, seed=0):
    n = len(X)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed)) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        j = idx[i:i + bs]
        yield X[j], y[j], j


# ----------------------------------------------------------------------------- models
class BigCNN(nn.Module):
    """Oversized baseline, 997,434 parameters with the defaults (c1=32, c2=64, c3=128, hidden=144)."""

    def __init__(self, c1=32, c2=64, c3=128, hidden=144):
        super().__init__()
        self.arch = dict(c1=c1, c2=c2, c3=c3, hidden=hidden)
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)      # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)      # 14 -> 7
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


class SmallCNN(nn.Module):
    """Student, 99,550 parameters with the defaults (c1=16, c2=32, hidden=60)."""

    def __init__(self, c1=16, c2=32, hidden=60):
        super().__init__()
        self.arch = dict(c1=c1, c2=c2, hidden=hidden)
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


CLASSES = {"BigCNN": BigCNN, "SmallCNN": SmallCNN}


def save_model(model, path):
    torch.save({"cls": type(model).__name__, "arch": model.arch, "state_dict": model.state_dict()}, path)


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    m = CLASSES[ck["cls"]](**ck["arch"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    return total, nonzero


def apply_masks(model, masks):
    """Multiply parameters by their 0/1 masks (keeps pruned weights exactly zero)."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, m in masks.items():
            params[name].mul_(m)


# ----------------------------------------------------------------------------- training / evaluation
@torch.no_grad()
def evaluate(model, X, y, bs=1000):
    model.eval()
    correct, loss_sum = 0, 0.0
    for xb, yb, _ in iter_batches(X, y, bs, False):
        out = model(xb)
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
    return loss_sum / len(X), correct / len(X)


@torch.no_grad()
def compute_logits(model, X, bs=1000):
    model.eval()
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


def train(model, data, epochs, lr, bs, seed, masks=None, loss_fn=None, tag=""):
    """Adam training. If masks are given they are re-applied after every step (mask fixed).
    loss_fn(outputs, labels, batch_indices) overrides cross-entropy (used for distillation)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, ytr = data["train"]
    hist = []
    if masks:
        apply_masks(model, masks)
    for ep in range(1, epochs + 1):
        model.train()
        set_seeds(seed + ep)
        for xb, yb, idx in iter_batches(Xtr, ytr, bs, True, seed + ep):
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = loss_fn(out, yb, idx) if loss_fn else F.cross_entropy(out, yb)
            loss.backward()
            opt.step()
            if masks:
                apply_masks(model, masks)
        vl, va = evaluate(model, *data["val"])
        hist.append({"epoch": ep, "val_loss": vl, "val_acc": va})
        print(f"  {tag} epoch {ep}/{epochs} val_loss={vl:.4f} val_acc={va:.4f}", flush=True)
    return hist


# ----------------------------------------------------------------------------- measurement
@torch.no_grad()
def latency_ms(model, batch, runs, warmup=5):
    """Median latency (ms) of a forward pass: `warmup` untimed calls, then `runs` timed calls."""
    model.eval()
    x = torch.randn(batch, 1, 28, 28)
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000


def dense_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def sparse_bytes(model):
    """CSR storage of every weight matrix (conv weights flattened to out x (in*k*k)); biases stay dense."""
    import scipy.sparse as sp
    arrays = {}
    for name, p in model.state_dict().items():
        a = p.detach().cpu().numpy()
        if name.endswith("weight") and a.ndim >= 2:
            m = sp.csr_matrix(a.reshape(a.shape[0], -1))
            arrays[name + ".data"] = m.data
            arrays[name + ".indices"] = m.indices.astype(np.int32)
            arrays[name + ".indptr"] = m.indptr.astype(np.int32)
            arrays[name + ".shape"] = np.array(m.shape, dtype=np.int64)
        else:
            arrays[name] = a
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def size_report(model):
    d, s = dense_bytes(model), sparse_bytes(model)
    return {"dense_B": len(d), "dense_gzip_B": len(gzip.compress(d, 6)),
            "sparse_csr_B": len(s), "sparse_csr_gzip_B": len(gzip.compress(s, 6))}


def count_macs(model):
    """(dense MACs, effective MACs) for one 1x28x28 sample. Effective = dense MACs x weight density per layer
    (what a perfect sparse kernel would execute; dense CPU kernels still execute the dense count)."""
    stats, hooks = [], []

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            c, h, w = out.shape[1], out.shape[2], out.shape[3]
            macs = c * h * w * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        else:
            macs = m.in_features * m.out_features
        density = float((m.weight != 0).float().mean())
        stats.append((macs, macs * density))

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28))
    for h in hooks:
        h.remove()
    return sum(s[0] for s in stats), sum(s[1] for s in stats)


def describe(model, name, cfg, test_acc=None):
    """One row of measurements for a model: accuracy, params, MACs, sizes, latency."""
    lat = cfg["latency"]
    total, nonzero = count_params(model)
    dm, em = count_macs(model)
    sz = size_report(model)
    return {"model": name, "test_acc": None if test_acc is None else round(test_acc, 4),
            "params": total, "nonzero_params": nonzero,
            "MACs_dense": dm, "MACs_nonzero": int(round(em)),
            "size_dense_KB": round(sz["dense_B"] / 1024, 1), "size_dense_gzip_KB": round(sz["dense_gzip_B"] / 1024, 1),
            "size_sparse_csr_KB": round(sz["sparse_csr_B"] / 1024, 1),
            "size_sparse_csr_gzip_KB": round(sz["sparse_csr_gzip_B"] / 1024, 1),
            "latency_b1_ms": round(latency_ms(model, 1, lat["runs_batch1"], lat["warmup"]), 4),
            "latency_b128_ms": round(latency_ms(model, 128, lat["runs_batch128"], lat["warmup"]), 4),
            "threads": torch.get_num_threads()}


# ----------------------------------------------------------------------------- files
def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {Path(path).relative_to(ROOT)}")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
