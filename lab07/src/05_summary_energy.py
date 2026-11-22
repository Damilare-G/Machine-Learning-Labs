"""Task 5: one table organised by the Ch. 9 efficiency pillars (data, model, compute, energy) + energy measurement.
Energy comes from codecarbon in offline mode (an ESTIMATE from CPU load/TDP, not a wall-power meter)."""
import time

import torch

from l7core import MODELS, RES, describe, ensure_dirs, evaluate, get_data, load_cfg, load_model, set_seeds, write_csv


def measure_energy(model, batches, cfg):
    """(mJ per inference, status). Runs `batches` batches of 128 inside a codecarbon tracker."""
    try:
        from codecarbon import OfflineEmissionsTracker
        tracker = OfflineEmissionsTracker(country_iso_code=cfg["energy"]["country_iso_code"], measure_power_secs=1,
                                          save_to_file=False, log_level="error")
        x = torch.randn(128, 1, 28, 28)
        model.eval()
        with torch.no_grad():
            model(x)
            tracker.start()
            t0 = time.perf_counter()
            for _ in range(batches):
                model(x)
            wall = time.perf_counter() - t0
            tracker.stop()
        kwh = float(tracker.final_emissions_data.energy_consumed)
        return kwh * 3.6e9 / (batches * 128), f"ok (loop {wall:.1f}s)"
    except Exception as e:                      # codecarbon can fail on some Windows setups: record, don't crash
        return None, f"unavailable: {type(e).__name__}: {str(e)[:80]}"


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    N = len(data["train"][0])
    bE, fE, sE = cfg["baseline"]["epochs"], cfg["pruning"]["finetune_epochs"], cfg["distillation"]["student_epochs"]
    plan = [
        ("Baseline BigCNN", "baseline", f"{bE} epochs x {N} samples, hard labels"),
        ("Global pruned 90% (masked, dense kernels)", "global_0.9", f"{bE}+{fE} epochs, hard labels"),
        ("Structured pruned 50% (physically smaller)", "structured_0.5", f"{bE}+{fE} epochs, hard labels"),
        ("Student, plain", "student_plain", f"{sE} epochs, hard labels"),
        ("Student, distilled", "student_distilled", f"{sE} epochs, hard + teacher soft labels (needs teacher pass)"),
    ]
    rows = []
    for label, fname, data_note in plan:
        path = MODELS / f"{fname}.pt"
        if not path.exists():
            print(f"skip {label}: {path.name} missing")
            continue
        m = load_model(path)
        _, acc = evaluate(m, *data["test"])
        d = describe(m, label, cfg, acc)
        mj, status = measure_energy(m, cfg["energy"]["batches"], cfg)
        executed = d["MACs_dense"]                       # dense CPU kernels execute every MAC, zero or not
        rows.append({"model": label, "DATA: training": data_note,
                     "MODEL: params (total / nonzero)": f"{d['params']:,} / {d['nonzero_params']:,}",
                     "MODEL: size dense KB": d["size_dense_KB"], "MODEL: size CSR KB": d["size_sparse_csr_KB"],
                     "COMPUTE: MACs executed (dense kernels)": executed,
                     "COMPUTE: MACs nonzero (ideal sparse)": d["MACs_nonzero"],
                     "COMPUTE: latency b1 ms": d["latency_b1_ms"], "COMPUTE: latency b128 ms": d["latency_b128_ms"],
                     "ENERGY: mJ per inference (codecarbon est.)": None if mj is None else round(mj, 4),
                     "energy status": status, "QUALITY: test acc": d["test_acc"]})
        print(rows[-1])
    write_csv(RES / "summary_table.csv", rows)
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (RES / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote results/summary_table.md")


if __name__ == "__main__":
    main()
