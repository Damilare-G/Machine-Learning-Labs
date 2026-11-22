"""Task 3: latency of dense vs pruned models, on-disk size dense vs sparse format, and a kernel microbenchmark
that explains why unstructured sparsity rarely speeds up dense CPU kernels."""
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import torch

from l7core import MODELS, RES, describe, ensure_dirs, evaluate, get_data, load_cfg, load_model, read_csv, set_seeds, write_csv


def bench(fn, runs, warmup=5):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    pc = cfg["pruning"]
    entries = [("baseline", "baseline", "dense baseline")]
    for method in ("global", "layerwise"):
        for s in pc["sparsities"]:
            if s == 0 and method == "layerwise":
                continue
            entries.append((f"{method}_{s}", f"{method}_{s}", f"{method} {s} (masked, dense kernels)"))
    for f in pc["structured_fractions"]:
        entries.append((f"structuredmasked_{f}", f"structuredmasked_{f}", f"structured {f} (masked only, dense kernels)"))
        entries.append((f"structured_{f}", f"structured_{f}", f"structured {f} (physically smaller)"))

    rows = []
    for fname, key, label in entries:
        path = MODELS / f"{fname}.pt"
        if not path.exists():
            print(f"skip {label}: {path.name} missing (run 02_prune.py first)")
            continue
        m = load_model(path)
        _, acc = evaluate(m, *data["test"])
        r = describe(m, label, cfg, acc)
        rows.append(r)
        print(r["model"], "| b1", r["latency_b1_ms"], "ms | b128", r["latency_b128_ms"], "ms | dense", r["size_dense_KB"],
              "KB | csr", r["size_sparse_csr_KB"], "KB")
    base = rows[0]
    for r in rows:
        r["speedup_b1_vs_baseline"] = round(base["latency_b1_ms"] / r["latency_b1_ms"], 2)
        r["speedup_b128_vs_baseline"] = round(base["latency_b128_ms"] / r["latency_b128_ms"], 2)
    write_csv(RES / "latency_size.csv", rows)

    # ------------- microbenchmark of the dominant layer (fc1: 144 x 6272): dense BLAS vs sparse CSR kernel
    rng = np.random.default_rng(42)
    mb = []
    for s in pc["sparsities"]:
        path = MODELS / f"global_{s}.pt"
        if not path.exists():
            continue
        W = load_model(path).fc1.weight.detach().numpy().astype(np.float32)
        Wc = sp.csr_matrix(W)
        row = {"global_target_sparsity": s, "fc1_actual_sparsity": round(1 - Wc.nnz / W.size, 4)}
        for batch, runs in ((1, 200), (128, 50)):
            x = rng.standard_normal((W.shape[1], batch)).astype(np.float32)
            assert np.allclose(W @ x, Wc @ x, atol=1e-3)
            row[f"dense_blas_b{batch}_ms"] = round(bench(lambda: W @ x, runs), 5)
            row[f"csr_b{batch}_ms"] = round(bench(lambda: Wc @ x, runs), 5)
        mb.append(row)
        print(row)
    if mb:
        write_csv(RES / "fc1_kernel_benchmark.csv", mb)

    # ------------- plots
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    unstr = [r for r in rows if "masked, dense kernels" in r["model"] or r["model"] == "dense baseline"]
    phys = [r for r in rows if "physically smaller" in r["model"]]
    xs = lambda rs: [100 * (1 - r["nonzero_params"] / base["params"]) for r in rs]
    ax[0].plot(xs(unstr), [r["latency_b1_ms"] for r in unstr], "o", label="unstructured (masked, dense kernels)")
    ax[0].plot([0] + [100 * (1 - r["params"] / base["params"]) for r in phys],
               [base["latency_b1_ms"]] + [r["latency_b1_ms"] for r in phys], "^-", label="structured (physically smaller)")
    ax[0].set(xlabel="parameters removed (%)", ylabel="batch-1 latency (ms)", title="Whole model, dense PyTorch kernels")
    ax[0].grid(alpha=.3); ax[0].legend()
    if mb:
        xs2 = [100 * r["fc1_actual_sparsity"] for r in mb]
        ax[1].plot(xs2, [r["dense_blas_b1_ms"] for r in mb], "o-", label="dense BLAS, batch 1")
        ax[1].plot(xs2, [r["csr_b1_ms"] for r in mb], "s--", label="CSR sparse, batch 1")
        ax[1].plot(xs2, [r["dense_blas_b128_ms"] for r in mb], "o-", label="dense BLAS, batch 128")
        ax[1].plot(xs2, [r["csr_b128_ms"] for r in mb], "s--", label="CSR sparse, batch 128")
        ax[1].set_yscale("log")
        ax[1].set(xlabel="fc1 sparsity (%)", ylabel="matmul time (ms, log)", title="fc1 kernel: dense vs sparse")
        ax[1].grid(alpha=.3); ax[1].legend()
    fig.tight_layout()
    fig.savefig(RES / "latency_vs_sparsity.png", dpi=150)
    print("wrote results/latency_vs_sparsity.png")


if __name__ == "__main__":
    main()
