"""Task 3: throughput vs batch size [1..128]; find where it stops improving."""
import torch

import l9core as C


def main():
    cfg = C.load_cfg(); C.ensure_dirs(); C.set_seeds(cfg["seed"])
    plt = C.plt
    model = C.load_torch_model()
    tc = cfg["throughput"]
    rows = []
    with torch.inference_mode():
        for b in tc["batch_sizes"]:
            x = C.make_input(b)
            ts = C.time_calls(lambda: model(x), cfg["warmup"], cfg["reps"])
            p = C.percentiles(ts)
            rows.append({"batch": b, **p, "throughput_img_s": round(b / (p["p50_ms"] / 1000), 1),
                         "latency_per_image_ms": round(p["p50_ms"] / b, 4)})
            print(rows[-1])
    best = max(r["throughput_img_s"] for r in rows)
    for r in rows:
        r["frac_of_best"] = round(r["throughput_img_s"] / best, 3)
    sat = next(r["batch"] for r in rows if r["frac_of_best"] >= tc["saturation_fraction"])
    flat = None
    for a, b in zip(rows, rows[1:]):
        if b["throughput_img_s"] / a["throughput_img_s"] - 1 < tc["min_gain"]:
            flat = a["batch"]; break
    C.write_csv(C.RES / "throughput.csv", rows)
    print(f"\nBest throughput {best:.0f} img/s.")
    print(f"First batch reaching {tc['saturation_fraction']:.0%} of the best: {sat}")
    print(f"First batch whose next doubling gains < {tc['min_gain']:.0%}: {flat}")

    bs = [r["batch"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(bs, [r["throughput_img_s"] for r in rows], "o-")
    ax[0].axvline(sat, color="red", ls="--", label=f"{tc['saturation_fraction']:.0%} of best at batch {sat}")
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("batch size"); ax[0].set_ylabel("throughput (images/s)")
    ax[0].set_title("Throughput vs batch size (median latency)"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(bs, [r["p50_ms"] for r in rows], "o-", label="p50")
    ax[1].plot(bs, [r["p95_ms"] for r in rows], "s--", label="p95")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("batch size"); ax[1].set_ylabel("batch latency (ms)")
    ax[1].set_title("Latency of one batch"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(C.RES / "throughput_vs_batch.png", dpi=150); plt.close(fig)
    print("wrote lab09/results/throughput_vs_batch.png")


if __name__ == "__main__":
    main()
