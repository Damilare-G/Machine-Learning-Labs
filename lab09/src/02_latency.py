"""Task 2: single-sample latency p50/p95/p99, histogram, and cold-start effects."""
import json
import subprocess
import sys

import numpy as np
import torch

import l9core as C


def main():
    cfg = C.load_cfg(); C.ensure_dirs(); C.set_seeds(cfg["seed"])
    plt = C.plt
    x = C.make_input(1)

    # ---- cold start, in this process: model loaded fresh, first calls timed one by one, NO warm-up
    model = C.load_torch_model()
    cold = []
    with torch.inference_mode():
        import time
        for _ in range(cfg["cold_calls"]):
            t0 = time.perf_counter(); model(x); cold.append((time.perf_counter() - t0) * 1000)
        # ---- protocol measurement: warm-up 10 (discarded), 100 repetitions
        ts = C.time_calls(lambda: model(x), cfg["warmup"], cfg["reps"])
        tail = C.time_calls(lambda: model(x), 0, cfg["tail_reps"])        # supplementary: more samples for a stable p99
    pr, pt = C.percentiles(ts), C.percentiles(tail)
    rows = [{"run": f"protocol (warm-up {cfg['warmup']}, {cfg['reps']} reps)", **pr},
            {"run": f"supplementary ({cfg['tail_reps']} reps, already warm)", **pt}]
    C.write_csv(C.RES / "latency_percentiles.csv", rows)
    C.write_csv(C.RES / "latency_samples.csv", [{"call": i + 1, "latency_ms": round(float(v), 5)} for i, v in enumerate(ts)])
    for r in rows:
        print(r)

    # ---- cold start summary
    p50 = pr["p50_ms"]
    first = cold[0]
    settle = next((i + 1 for i, v in enumerate(cold) if all(w <= 1.5 * p50 for w in cold[i:])), None)
    print(f"\nCold start (this process): first call {first:.3f} ms = {first / p50:.1f}x the warm p50 ({p50:.3f} ms); "
          f"calls settle within 1.5x p50 from call #{settle}")

    # ---- cold start, fresh processes (includes lazy initialisation that only happens in a new process)
    probes = []
    for i in range(cfg["cold_probes"]):
        out = subprocess.run([sys.executable, str(C.SRC / "cold_start_probe.py")] + (["--fake"] if C.FAKE else []),
                             capture_output=True, text=True, timeout=300)
        line = [l for l in out.stdout.splitlines() if l.startswith("PROBE_JSON ")]
        if not line:
            print("probe failed:", out.stderr[-400:]); continue
        d = json.loads(line[0][len("PROBE_JSON "):])
        probes.append(d)
        print(f"fresh process {i + 1}: model load {d['load_ms']:.1f} ms, first inference {d['calls_ms'][0]:.3f} ms, "
              f"6th inference {d['calls_ms'][5]:.3f} ms")
    cold_rows = [{"source": "same process", "call": i + 1, "latency_ms": round(v, 4)} for i, v in enumerate(cold)]
    cold_rows += [{"source": f"fresh process {i + 1}", "call": j + 1, "latency_ms": round(v, 4), "model_load_ms": round(d["load_ms"], 2)}
                  for i, d in enumerate(probes) for j, v in enumerate(d["calls_ms"])]
    C.write_csv(C.RES / "cold_start.csv", cold_rows)

    # ---- plots
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].hist(ts, bins=30, color="#4c78a8", edgecolor="white")
    for k, c in (("p50_ms", "green"), ("p95_ms", "orange"), ("p99_ms", "red")):
        ax[0].axvline(pr[k], color=c, ls="--", label=f"{k[:3]} = {pr[k]:.3f} ms")
    ax[0].set_xlabel("single-sample latency (ms)"); ax[0].set_ylabel("count")
    ax[0].set_title(f"Latency histogram ({cfg['reps']} reps after {cfg['warmup']} warm-up)"); ax[0].legend()
    ax[1].plot(range(1, len(ts) + 1), ts, lw=0.8, color="#4c78a8")
    ax[1].axhline(pr["p50_ms"], color="green", ls="--", lw=1)
    ax[1].set_xlabel("repetition (in order)"); ax[1].set_ylabel("latency (ms)"); ax[1].set_title("Latency per repetition (drift / outliers)")
    fig.tight_layout(); fig.savefig(C.RES / "latency_histogram.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(range(1, len(cold) + 1), cold, "o-", label="same process (no warm-up)")
    for i, d in enumerate(probes):
        ax.plot(range(1, len(d["calls_ms"]) + 1), d["calls_ms"], "x--", alpha=0.7, label="fresh process" if i == 0 else None)
    ax.axhline(p50, color="green", ls=":", label=f"warm p50 = {p50:.3f} ms")
    ax.set_yscale("log"); ax.set_xlabel("call number since start"); ax.set_ylabel("latency (ms, log)")
    ax.set_title("Cold-start effect"); ax.legend(); fig.tight_layout(); fig.savefig(C.RES / "cold_start.png", dpi=150); plt.close(fig)
    print("wrote lab09/results/latency_histogram.png, cold_start.png")


if __name__ == "__main__":
    main()
