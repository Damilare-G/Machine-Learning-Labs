"""Run in a FRESH Python process by 02_latency.py: times model load and the very first inference calls (cold start)."""
import json
import time

import torch

from l9core import load_torch_model, make_input

if __name__ == "__main__":
    t0 = time.perf_counter(); model = load_torch_model(); load_ms = (time.perf_counter() - t0) * 1000
    x = make_input(1)
    calls = []
    with torch.inference_mode():
        for _ in range(6):
            t0 = time.perf_counter(); model(x); calls.append((time.perf_counter() - t0) * 1000)
    print("PROBE_JSON " + json.dumps({"load_ms": load_ms, "calls_ms": calls}))
