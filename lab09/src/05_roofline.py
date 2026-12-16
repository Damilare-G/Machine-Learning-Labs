"""Task 5: roofline-style experiment. Matmul FLOP/s (2n^3/t), element-wise add bandwidth (3*4*N/t), peak lookup, classification."""
import numpy as np
import torch

import l9core as C


def main():
    cfg = C.load_cfg(); C.ensure_dirs(); C.set_seeds(cfg["seed"])
    plt = C.plt
    rc = cfg["roofline"]
    if rc["threads"]:
        torch.set_num_threads(int(rc["threads"]))
    print(f"threads used: {torch.get_num_threads()}")
    g = torch.Generator().manual_seed(cfg["seed"])

    # ---- matrix multiplications: achieved FLOP/s = 2 n^3 / time
    mm = []
    for n in rc["matmul_sizes"]:
        a, b, c = (torch.randn(n, n, generator=g) for _ in range(3))
        ts = C.time_calls(lambda: torch.mm(a, b, out=c), rc["warmup"], rc["reps"][n]) / 1000.0
        flops = 2 * n ** 3
        mm.append({"workload": f"matmul n={n}", "size": n, "flops": flops, "bytes": 12 * n * n,
                   "arith_intensity_flop_per_byte": round(flops / (12 * n * n), 3),
                   "achieved_gflops_median": round(flops / float(np.median(ts)) / 1e9, 2),
                   "achieved_gflops_best": round(flops / float(ts.min()) / 1e9, 2), "reps": rc["reps"][n]})
        print(mm[-1])

    # ---- element-wise add: achieved bandwidth = 3 * 4 * N / time (read a, read b, write c; float32)
    def add_bw(N):
        a, b, c = (torch.randn(N, generator=g) for _ in range(3))
        ts = C.time_calls(lambda: torch.add(a, b, out=c), rc["warmup"], 30) / 1000.0
        return 12 * N / float(np.median(ts)) / 1e9, 12 * N / float(ts.min()) / 1e9, float(np.median(ts))

    sweep = []
    for e in rc["sweep_exps"]:
        N = 2 ** e
        bw, bwbest, t = add_bw(N)
        sweep.append({"N": N, "array_MB_each": round(4 * N / 2 ** 20, 2), "achieved_GBps_median": round(bw, 2), "achieved_GBps_best": round(bwbest, 2)})
        print(sweep[-1])
    C.write_csv(C.RES / "bandwidth_sweep.csv", sweep)
    N = 2 ** rc["add_n_exp"]
    bw, bwbest, t = add_bw(N)
    add = {"workload": f"add N=2^{rc['add_n_exp']}", "size": N, "flops": N, "bytes": 12 * N,
           "arith_intensity_flop_per_byte": round(1 / 12, 4), "achieved_gflops_median": round(N / t / 1e9, 3),
           "achieved_gflops_best": round(N / t / 1e9, 3), "achieved_GBps_median": round(bw, 2), "achieved_GBps_best": round(bwbest, 2)}
    print(add)

    # ---- ceilings: published peaks if filled in, else measured fallback (clearly labelled)
    pub = rc["peak_gflops_fp32"] and rc["peak_mem_bw_gbs"]
    meas_P = max(r["achieved_gflops_best"] for r in mm)
    meas_B = max(add["achieved_GBps_best"], max(s["achieved_GBps_best"] for s in sweep if s["N"] >= 2 ** 22) if any(s["N"] >= 2 ** 22 for s in sweep) else 0)
    if pub:
        P, B, src = float(rc["peak_gflops_fp32"]), float(rc["peak_mem_bw_gbs"]), f"published ({rc['cpu_model']}; {rc['peak_source']})"
    else:
        P, B, src = meas_P, meas_B, "MEASURED best achieved (no published peak in config.yaml yet; fill it in and rerun)"
        print("\n*** WARNING: peak_gflops_fp32 / peak_mem_bw_gbs are not set in config.yaml. Using the best MEASURED values as ceilings.")
        print("*** The task asks for the CPU's PUBLISHED peak: run 00_env_check.py, look it up, fill the config, rerun this script.\n")
    ridge = P / B
    rows = []
    for r in mm + [add]:
        ai = r["arith_intensity_flop_per_byte"]
        cls = "compute-bound" if ai >= ridge else "memory-bound"
        row = dict(r); row.update({"ridge_point_flop_per_byte": round(ridge, 3), "classification_by_AI": cls, "ceiling_source": src,
                                   "pct_of_compute_peak": round(100 * r["achieved_gflops_median"] / P, 2)})
        if "achieved_GBps_median" in r:
            row["pct_of_bandwidth_peak"] = round(100 * r["achieved_GBps_median"] / B, 2)
        rows.append(row)
    C.write_csv(C.RES / "roofline_classification.csv", rows)
    print(f"\nceilings: peak {P:.1f} GFLOP/s, bandwidth {B:.1f} GB/s, ridge point {ridge:.2f} FLOP/byte ({src})")
    for r in rows:
        extra = f"{r['pct_of_bandwidth_peak']}% of peak bandwidth" if "pct_of_bandwidth_peak" in r else f"{r['pct_of_compute_peak']}% of peak compute"
        print(f"{r['workload']:>18}: AI {r['arith_intensity_flop_per_byte']:>7} FLOP/B -> {r['classification_by_AI']:<13} ({extra})")

    # ---- roofline plot
    ai = np.logspace(-1.5, 3, 200)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.loglog(ai, np.minimum(P, B * ai), "k-", lw=2, label=f"roofline ({'published' if pub else 'measured'}): {P:.0f} GFLOP/s, {B:.0f} GB/s")
    ax.axvline(ridge, color="gray", ls=":", label=f"ridge point {ridge:.1f} FLOP/B")
    ax.loglog([r["arith_intensity_flop_per_byte"] for r in mm], [r["achieved_gflops_median"] for r in mm], "o", ms=8, label="matmul (n labelled)")
    for r in mm:
        ax.annotate(str(r["size"]), (r["arith_intensity_flop_per_byte"], r["achieved_gflops_median"]), textcoords="offset points", xytext=(5, -12))
    ax.loglog([add["arith_intensity_flop_per_byte"]], [add["achieved_gflops_median"]], "s", ms=9, color="red", label="element-wise add")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)"); ax.set_ylabel("achieved GFLOP/s"); ax.set_title("Roofline-style analysis")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(C.RES / "roofline.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogx([s["array_MB_each"] for s in sweep], [s["achieved_GBps_median"] for s in sweep], "o-")
    if pub:
        ax.axhline(B, color="red", ls="--", label=f"published peak {B:.0f} GB/s"); ax.legend()
    ax.set_xlabel("size of each array (MB)"); ax.set_ylabel("achieved bandwidth (GB/s)"); ax.set_title("Element-wise add: bandwidth vs working-set size")
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(C.RES / "bandwidth_sweep.png", dpi=150); plt.close(fig)
    print("wrote lab09/results/roofline.png, bandwidth_sweep.png")


if __name__ == "__main__":
    main()
