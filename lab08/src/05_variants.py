"""Task 5: model-variant comparison (baseline, pruned, distilled, dynamic, static, pruned+quant, distilled+quant),
accuracy-vs-latency and accuracy-vs-size plots, and a deployment decision per tier from the config budgets."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from l8core import (RES, calibration_set, dynamic_quantize, ensure_dirs, get_data, load_cfg, load_model, measure,
                    pick_backend, set_seeds, static_quantize, write_csv)


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    backend = pick_backend(cfg)
    data = get_data(cfg)
    qc = cfg["quant"]
    calib = calibration_set(data, "train", qc["calib_images"], cfg["seed"])
    base, pruned, dist = (load_model(cfg["models"][k]) for k in ("baseline", "pruned", "distilled"))

    plan = [("baseline", "baseline fp32", base, "-"), ("pruned", "pruned fp32", pruned, "-"), ("distilled", "distilled fp32", dist, "-"),
            ("dynamic", "baseline + dynamic int8", dynamic_quantize(base), backend),
            ("static", "baseline + static int8", static_quantize(base, calib, backend, qc["calib_batch"]), backend),
            ("pruned+quant", "pruned + static int8", static_quantize(pruned, calib, backend, qc["calib_batch"]), backend),
            ("distilled+quant", "distilled + static int8", static_quantize(dist, calib, backend, qc["calib_batch"]), backend),
            ("pruned+dynamic", "pruned + dynamic int8", dynamic_quantize(pruned), backend),
            ("distilled+dynamic", "distilled + dynamic int8", dynamic_quantize(dist), backend)]
    rows = []
    for key, name, m, be in plan:
        r = measure(m, name, data, cfg, be)
        r["key"] = key
        rows.append(r); print(r)
    b = rows[0]
    for r in rows:
        r["size_vs_baseline"] = round(r["size_KB"] / b["size_KB"], 3)
        r["speedup_b1_vs_baseline"] = round(b["latency_b1_ms"] / r["latency_b1_ms"], 2)
        r["acc_change_pp"] = round(100 * (r["test_acc"] - b["test_acc"]), 2)
    write_csv(RES / "variant_table.csv", rows)
    cols = ["variant", "test_acc", "size_KB", "latency_b1_ms", "latency_b128_ms", "acc_change_pp", "size_vs_baseline", "speedup_b1_vs_baseline"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (RES / "variant_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for r in rows:
        ax[0].scatter(r["latency_b1_ms"], 100 * r["test_acc"], s=60)
        ax[0].annotate(r["key"], (r["latency_b1_ms"], 100 * r["test_acc"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax[1].scatter(r["size_KB"], 100 * r["test_acc"], s=60)
        ax[1].annotate(r["key"], (r["size_KB"], 100 * r["test_acc"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax[0].set(xlabel="single-sample latency (ms)", ylabel="test accuracy (%)", title="Accuracy vs latency")
    ax[1].set(xlabel="size on disk (KB, log)", ylabel="test accuracy (%)", title="Accuracy vs size"); ax[1].set_xscale("log")
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RES / "variants_accuracy_latency_size.png", dpi=150)

    # deployment decision: keep variants that fit the tier's size AND single-sample latency budget, then apply the tier's policy
    tol = cfg.get("decision", {}).get("tolerance_pp", 1.0) / 100
    policy = {"Cloud": ("accuracy", "highest accuracy"),
              "Edge": ("latency_b1_ms", f"lowest latency within {tol * 100:.1f} pp of the best feasible accuracy"),
              "Mobile": ("size_KB", f"smallest size within {tol * 100:.1f} pp of the best feasible accuracy"),
              "TinyML": ("size_KB", f"smallest size within {tol * 100:.1f} pp of the best feasible accuracy")}
    lines = ["# Deployment decision (from results/variant_table.csv)", "",
             "A variant is feasible if its size and single-sample latency fit the tier budget. Tier policies: Cloud = highest accuracy; "
             f"Edge = fastest within {tol * 100:.1f} pp of the best accuracy; Mobile and TinyML = smallest within {tol * 100:.1f} pp.",
             "Memory is not measured in this lab, so size on disk is the memory proxy. Latency was measured on this laptop CPU, not on the target device.", ""]
    for tier, bud in cfg["budgets"].items():
        ok = [r for r in rows if r["size_KB"] <= bud["size_kb"] and r["latency_b1_ms"] <= bud["latency_ms"]]
        if ok:
            key, why = policy[tier]
            top = max(r["test_acc"] for r in ok)
            near = [r for r in ok if top - r["test_acc"] <= tol]
            best = max(ok, key=lambda r: (r["test_acc"], -r["latency_b1_ms"])) if key == "accuracy" else min(near, key=lambda r: r[key])
            lines.append(f"- **{tier}** (<= {bud['size_kb']} KB, <= {bud['latency_ms']} ms; policy: {why}): **{best['variant']}**, acc {best['test_acc']}, "
                         f"{best['size_KB']} KB, {best['latency_b1_ms']} ms. Feasible: {len(ok)} of {len(rows)} variants.")
        else:
            smallest = min(rows, key=lambda r: r["size_KB"])
            lines.append(f"- **{tier}** (<= {bud['size_kb']} KB, <= {bud['latency_ms']} ms): **no variant fits.** Closest is "
                         f"{smallest['variant']} at {smallest['size_KB']} KB (budget {bud['size_kb']} KB), {smallest['latency_b1_ms']} ms, acc {smallest['test_acc']}.")
    (RES / "deployment_decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
