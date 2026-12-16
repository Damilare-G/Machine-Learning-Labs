"""Task 4: vary CPU thread count [1,2,4,8,max]; plot speedup against ideal linear speedup."""
import torch

import l9core as C


def main():
    cfg = C.load_cfg(); C.ensure_dirs(); C.set_seeds(cfg["seed"])
    plt = C.plt
    info = C.system_info()
    counts = C.resolve_threads(cfg["threads"]["counts"])
    skipped = [t for t in cfg["threads"]["counts"] if t != "max" and int(t) > (info["logical_cpus"] or 1)]
    print(f"logical CPUs: {info['logical_cpus']}, physical cores: {info['physical_cores']}; thread counts tested: {counts}"
          + (f" (skipped, more than the CPU has: {skipped})" if skipped else ""))
    model = C.load_torch_model()
    rows = []
    with torch.inference_mode():
        for b in cfg["threads"]["batches"]:
            x = C.make_input(b)
            base = None
            for n in counts:
                torch.set_num_threads(n)
                ts = C.time_calls(lambda: model(x), cfg["warmup"], cfg["reps"])
                p = C.percentiles(ts)
                base = base or p["p50_ms"]
                rows.append({"batch": b, "threads": n, "torch_reports_threads": torch.get_num_threads(), **p,
                             "speedup_vs_1": round(base / p["p50_ms"], 3), "ideal_speedup": n,
                             "efficiency": round(base / p["p50_ms"] / n, 3)})
                print(rows[-1])
    C.write_csv(C.RES / "thread_scaling.csv", rows)
    fig, ax = plt.subplots(1, len(cfg["threads"]["batches"]), figsize=(6 * len(cfg["threads"]["batches"]), 4.6), squeeze=False)
    for a, b in zip(ax[0], cfg["threads"]["batches"]):
        sub = [r for r in rows if r["batch"] == b]
        a.plot(counts, counts, "k--", label="ideal linear speedup")
        a.plot([r["threads"] for r in sub], [r["speedup_vs_1"] for r in sub], "o-", label="measured")
        if info["physical_cores"]:
            a.axvline(info["physical_cores"], color="gray", ls=":", label=f"{info['physical_cores']} physical cores")
        a.set_xlabel("threads"); a.set_ylabel("speedup vs 1 thread"); a.set_title(f"batch {b}"); a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(C.RES / "thread_speedup.png", dpi=150); plt.close(fig)
    print("wrote lab09/results/thread_speedup.png")


if __name__ == "__main__":
    main()
