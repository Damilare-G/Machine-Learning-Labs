"""Task 7: PyTorch vs ONNX Runtime under the SAME protocol; is the difference bigger than run-to-run variation?"""
import numpy as np
import onnxruntime as ort
import torch

import l9core as C


def boot_ci(a, b, n, seed):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    ratios = [rng.choice(a, len(a)).mean() / rng.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(diffs, [2.5, 97.5]), np.percentile(ratios, [2.5, 97.5])


def main():
    cfg = C.load_cfg(); C.ensure_dirs(); C.set_seeds(cfg["seed"])
    plt = C.plt
    cc = cfg["compare"]
    threads = min(cc["threads"], C.os.cpu_count() or 1)
    torch.set_num_threads(threads)
    model = C.load_torch_model()
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(C.get_onnx_path(model)), so, providers=["CPUExecutionProvider"])
    print(f"torch {torch.__version__}, onnxruntime {ort.__version__}, {threads} threads each, CPUExecutionProvider")
    rows, trial_rows = [], []
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    with torch.inference_mode():
        for ax, (batch, reps) in zip(axs, ((1, cc["reps_batch1"]), (128, cc["reps_batch128"]))):
            xt = C.make_input(batch); xn = xt.numpy()
            diff = float(np.abs(model(xt).numpy() - sess.run(None, {"input": xn})[0]).max())
            fns = {"pytorch": lambda: model(xt), "onnxruntime": lambda: sess.run(None, {"input": xn})}
            med = {k: [] for k in fns}
            for t in range(cc["trials"]):
                order = list(fns) if t % 2 == 0 else list(reversed(fns))        # alternate order to cancel drift
                for name in order:
                    ts = C.time_calls(fns[name], cfg["warmup"], reps)
                    p = C.percentiles(ts); med[name].append(p["p50_ms"])
                    trial_rows.append({"batch": batch, "runtime": name, "trial": t + 1, **p})
            a, b = np.array(med["pytorch"]), np.array(med["onnxruntime"])
            sa, sb = float(a.std(ddof=1)), float(b.std(ddof=1))
            am, bm = float(a.mean()), float(b.mean())
            d = am - bm
            (lo, hi), (rlo, rhi) = boot_ci(a, b, cc["bootstrap"], cfg["seed"]); lo, hi, rlo, rhi = map(float, (lo, hi, rlo, rhi))
            exceeds = bool(abs(d) > 2 * max(sa, sb) and (lo > 0 or hi < 0))
            row = {"batch": batch, "trials": cc["trials"], "reps_per_trial": reps, "threads": threads,
                   "pytorch_mean_of_p50_ms": round(am, 4), "pytorch_std_ms": round(sa, 4), "pytorch_cv_pct": round(100 * sa / am, 2),
                   "ort_mean_of_p50_ms": round(bm, 4), "ort_std_ms": round(sb, 4), "ort_cv_pct": round(100 * sb / bm, 2),
                   "diff_ms_pytorch_minus_ort": round(d, 4), "diff_95ci_low": round(float(lo), 4), "diff_95ci_high": round(float(hi), 4),
                   "speedup_ort_over_pytorch": round(am / bm, 3), "speedup_95ci": f"[{rlo:.3f}, {rhi:.3f}]",
                   "max_abs_output_diff": f"{diff:.2e}", "exceeds_run_to_run_variation": exceeds}
            rows.append(row); print(row)
            print(f"  -> batch {batch}: difference {d:.4f} ms vs run-to-run std {max(sa, sb):.4f} ms; 95% CI [{lo:.4f}, {hi:.4f}] -> "
                  f"{'EXCEEDS' if exceeds else 'does NOT clearly exceed'} run-to-run variation")
            ax.plot([1] * len(a), a, "o", alpha=0.7, label="PyTorch"); ax.plot([2] * len(b), b, "s", alpha=0.7, label="ONNX Runtime")
            ax.errorbar([1, 2], [am, bm], yerr=[sa, sb], fmt="_", color="k", capsize=8, ms=20)
            ax.set_xticks([1, 2]); ax.set_xticklabels(["PyTorch", "ONNX Runtime"]); ax.set_ylabel("trial median latency (ms)")
            ax.set_title(f"batch {batch}: {cc['trials']} trials (bars = mean ± 1 std)"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(C.RES / "runtime_comparison.png", dpi=150); plt.close(fig)
    C.write_csv(C.RES / "runtime_comparison.csv", rows)
    C.write_csv(C.RES / "runtime_comparison_trials.csv", trial_rows)
    print("wrote lab09/results/runtime_comparison.png")


if __name__ == "__main__":
    main()
