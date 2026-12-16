"""Shared helpers for Lab 9: config, environment info, timing, percentiles, Lab 7/8 model + ONNX loading."""
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "lab09"
RES = LAB / "results"
SRC = LAB / "src"
if "--fake" in sys.argv or os.environ.get("LAB9_FAKE") == "1":     # smoke tests only: random weights/data
    os.environ["LAB8_FAKE"] = "1"
sys.path.insert(0, str(ROOT / "lab08" / "src"))                    # reuse the Lab 7/8 model + data code

import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402,F401
import torch                                                       # noqa: E402
import l8core                                                      # noqa: E402

FAKE = l8core.FAKE
ONNX_PATH = l8core.OUT / "baseline.onnx"


def load_cfg():
    cfg = yaml.safe_load(open(LAB / "config.yaml", encoding="utf-8"))
    cfg["quick"] = "--quick" in sys.argv or os.environ.get("LAB9_QUICK") == "1"
    if cfg["quick"]:
        cfg.update(warmup=2, reps=10, tail_reps=50, cold_calls=8, cold_probes=2)
        cfg["throughput"]["batch_sizes"] = [1, 4, 16, 64]
        r = cfg["roofline"]
        r.update(matmul_sizes=[128, 256, 512], reps={128: 10, 256: 10, 512: 5}, add_n_exp=22, sweep_exps=[16, 20, 22])
        cfg["energy"].update(inference_images=200)
        cfg["compare"].update(trials=3, reps_batch1=10, reps_batch128=5, bootstrap=1000)
    return cfg


def set_seeds(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def ensure_dirs():
    RES.mkdir(exist_ok=True); l8core.OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------------------- environment
def cpu_name():
    try:
        sysname = platform.system()
        if sysname == "Windows":
            try:                                              # registry: no subprocess, works without PowerShell
                import winreg
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                    name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
                    if name:
                        return name
            except Exception:
                pass
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            if out:
                return out
        elif sysname == "Linux":
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif sysname == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def system_info():
    info = {"cpu_model": cpu_name(), "platform": platform.platform(), "machine": platform.machine(),
            "python": sys.version.split()[0], "torch": torch.__version__, "torch_threads_default": torch.get_num_threads(),
            "logical_cpus": os.cpu_count(), "physical_cores": None, "on_ac_power": None, "battery_percent": None}
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        b = psutil.sensors_battery()
        if b is not None:
            info["on_ac_power"] = bool(b.power_plugged); info["battery_percent"] = round(b.percent, 1)
    except Exception:
        pass
    try:
        import onnxruntime
        info["onnxruntime"] = onnxruntime.__version__
    except Exception:
        info["onnxruntime"] = None
    return info


# ---------------------------------------------------------------------------------------- timing
def time_calls(fn, warmup, reps):
    """Run fn `warmup` times (discarded), then `reps` times; return per-call latency in ms (numpy array, in call order)."""
    for _ in range(warmup):
        fn()
    ts = np.empty(reps)
    for i in range(reps):
        t0 = time.perf_counter(); fn(); ts[i] = time.perf_counter() - t0
    return ts * 1000.0


def percentiles(ts):
    p50, p95, p99 = np.percentile(ts, [50, 95, 99])          # linear interpolation
    return {"n": int(len(ts)), "p50_ms": round(float(p50), 4), "p95_ms": round(float(p95), 4), "p99_ms": round(float(p99), 4),
            "mean_ms": round(float(np.mean(ts)), 4), "std_ms": round(float(np.std(ts, ddof=1)), 4),
            "min_ms": round(float(np.min(ts)), 4), "max_ms": round(float(np.max(ts)), 4)}


def write_csv(path, rows):
    import csv
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------------------- model + input
def load_torch_model():
    return l8core.load_model(load_cfg()["model"])


def make_input(batch, seed=42):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 1, 28, 28, generator=g)


def get_onnx_path(model=None):
    """Lab 8 wrote data/lab08/baseline.onnx. If it is missing (e.g. fresh clone), export it again with the same settings."""
    if ONNX_PATH.exists():
        return ONNX_PATH
    ensure_dirs()
    model = model or load_torch_model()
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(ONNX_PATH), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    print(f"(re-exported {ONNX_PATH})")
    return ONNX_PATH


def resolve_threads(spec):
    mx = os.cpu_count() or 1
    out = []
    for t in spec:
        n = mx if t == "max" else int(t)
        if n <= mx and n not in out:
            out.append(n)
    return out
