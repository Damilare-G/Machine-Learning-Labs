"""Task 3: post-training static quantization. Calibrate on 500 random TRAINING images; also show what happens with
unrepresentative calibration data (Gaussian noise, a single class) to demonstrate why the subset must represent real data."""
from l8core import (RES, calibration_set, ensure_dirs, get_data, load_cfg, load_model, measure, pick_backend, set_seeds,
                    static_quantize, write_csv, evaluate)


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    backend = pick_backend(cfg)
    print("quantization backend:", backend)
    data = get_data(cfg)
    qc = cfg["quant"]
    model = load_model(cfg["models"]["baseline"])
    fp = measure(model, "baseline fp32", data, cfg, "-")
    rows = [fp]

    sq = static_quantize(model, calibration_set(data, "train", qc["calib_images"], cfg["seed"]), backend, qc["calib_batch"])
    main_row = measure(sq, f"baseline static int8 (calib: {qc['calib_images']} random train images)", data, cfg, backend)
    rows.append(main_row)

    exp = []
    for kind, label in (("train", "500 random training images (correct)"), ("noise", "500 Gaussian-noise images"),
                        ("one_class", "500 images of ONE class (class 0)")):
        m = static_quantize(model, calibration_set(data, kind, qc["calib_images"], cfg["seed"]), backend, qc["calib_batch"])
        acc = evaluate(m, *data["test"])
        exp.append({"calibration_data": label, "test_acc": round(acc, 4), "acc_drop_vs_fp32_pp": round(100 * (fp["test_acc"] - acc), 2)})
        print(exp[-1])

    for r in rows:
        r["size_vs_fp32"] = round(r["size_KB"] / fp["size_KB"], 3)
        r["speedup_b1"] = round(fp["latency_b1_ms"] / r["latency_b1_ms"], 2)
        r["speedup_b128"] = round(fp["latency_b128_ms"] / r["latency_b128_ms"], 2)
        r["acc_drop_pp"] = round(100 * (fp["test_acc"] - r["test_acc"]), 2)
    write_csv(RES / "static_quant.csv", rows)
    write_csv(RES / "calibration_experiment.csv", exp)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
