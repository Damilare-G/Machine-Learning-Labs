"""Task 2: magnitude pruning. Unstructured (global and layer-wise) at [0, .25, .5, .75, .9, .95] and
structured (whole filters by L2 norm) at [10%, 25%, 50%]. Each target starts from the dense baseline,
is fine-tuned for 3 epochs with the mask FIXED, and is evaluated on the test set before and after."""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import l7prune as P
from l7core import (MODELS, RES, count_params, ensure_dirs, evaluate, get_data, load_cfg, load_model, save_model,
                    set_seeds, train, write_csv)


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    base = load_model(MODELS / "baseline.pt")
    base_total, _ = count_params(base)
    _, base_acc = evaluate(base, *data["test"])
    pc, bs, seed = cfg["pruning"], cfg["data"]["batch_size"], cfg["seed"]
    rows = []

    # ---------------- unstructured: global and layer-wise
    for method, make in (("global", P.global_masks), ("layerwise", P.layerwise_masks)):
        for s in pc["sparsities"]:
            if s == 0 and method == "layerwise":          # identical to global at 0: reuse
                r = dict(rows[0]); r["method"] = "layerwise"; rows.append(r)
                continue
            print(f"\n=== {method} pruning, sparsity {s}")
            m = copy.deepcopy(base)
            masks = make(m, s)
            P.apply_masks(m, masks)
            _, acc_pruned = evaluate(m, *data["test"])
            train(m, data, pc["finetune_epochs"], pc["finetune_lr"], bs, seed, masks=masks, tag=f"{method} {s}")
            _, acc_ft = evaluate(m, *data["test"])
            _, val_ft = evaluate(m, *data["val"])
            sp, per_layer = P.weight_sparsity(m)
            total, nonzero = count_params(m)
            save_model(m, MODELS / f"{method}_{s}.pt")
            rows.append({"method": method, "target": s, "achieved_weight_sparsity": round(sp, 4),
                         "params_removed_frac": round(1 - nonzero / base_total, 4), "nonzero_params": nonzero,
                         "physical_params": total, "test_acc_after_prune": round(acc_pruned, 4),
                         "test_acc_after_finetune": round(acc_ft, 4), "val_acc_after_finetune": round(val_ft, 4),
                         "finetune_epochs": pc["finetune_epochs"], "mask_intact": P.mask_intact(m, masks),
                         "detail": "per-layer zeros: " + ", ".join(f"{k.split('.')[0]}={v:.2f}" for k, v in per_layer.items())})
            print(rows[-1])

    # ---------------- structured: remove whole filters by L2 norm
    for frac in pc["structured_fractions"]:
        print(f"\n=== structured pruning, {int(frac * 100)}% of filters per conv layer")
        m = copy.deepcopy(base)
        keep = P.structured_keep(m, frac)
        masks = P.structured_masks(m, keep)
        P.apply_masks(m, masks)
        _, acc_pruned = evaluate(m, *data["test"])
        train(m, data, pc["finetune_epochs"], pc["finetune_lr"], bs, seed, masks=masks, tag=f"structured {frac}")
        _, acc_ft = evaluate(m, *data["test"])
        _, val_ft = evaluate(m, *data["val"])
        small = P.materialize(m, keep)                       # physically smaller dense model
        Xt = data["test"][0][:1000]
        diff = float((m.eval()(Xt) - small(Xt)).abs().max())
        _, acc_small = evaluate(small, *data["test"])
        small_total, _ = count_params(small)
        save_model(m, MODELS / f"structuredmasked_{frac}.pt")
        save_model(small, MODELS / f"structured_{frac}.pt")
        rows.append({"method": "structured", "target": frac,
                     "achieved_weight_sparsity": round(P.weight_sparsity(m)[0], 4),
                     "params_removed_frac": round(1 - small_total / base_total, 4), "nonzero_params": small_total,
                     "physical_params": small_total, "test_acc_after_prune": round(acc_pruned, 4),
                     "test_acc_after_finetune": round(acc_ft, 4), "val_acc_after_finetune": round(val_ft, 4),
                     "finetune_epochs": pc["finetune_epochs"], "mask_intact": P.mask_intact(m, masks),
                     "detail": f"filters kept {[len(keep[c]) for c in P.CONV]}; materialised-vs-masked max|diff|={diff:.2e}; "
                               f"materialised test acc={acc_small:.4f}"})
        print(rows[-1])

    write_csv(RES / "pruning_results.csv", rows)

    # ---------------- plots: accuracy vs fraction of parameters removed
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, key, title in ((ax[0], "test_acc_after_finetune", f"after {pc['finetune_epochs']}-epoch fine-tune (mask fixed)"),
                          (ax[1], "test_acc_after_prune", "right after pruning (no fine-tune)")):
        for method, style in (("global", "o-"), ("layerwise", "s--"), ("structured", "^-")):
            pts = sorted((r["params_removed_frac"], r[key]) for r in rows if r["method"] == method)
            a.plot([100 * x for x, _ in pts], [100 * y for _, y in pts], style, label=method)
        a.axhline(100 * base_acc, color="gray", ls=":", label="dense baseline")
        a.set(xlabel="parameters removed (%)", ylabel="test accuracy (%)", title=title)
        a.grid(alpha=.3); a.legend()
    fig.tight_layout()
    fig.savefig(RES / "pruning_curves.png", dpi=150)
    print("wrote results/pruning_curves.png")


if __name__ == "__main__":
    main()
