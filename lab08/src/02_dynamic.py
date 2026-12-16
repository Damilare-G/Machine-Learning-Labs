"""Task 2: post-training dynamic quantization (int8 Linear weights). Measures accuracy, size, latency; records backend."""
from l8core import (RES, dynamic_quantize, ensure_dirs, get_data, load_cfg, load_model, measure, pick_backend, set_seeds, write_csv)


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    backend = pick_backend(cfg)
    print("quantization backend:", backend)
    data = get_data(cfg)
    model = load_model(cfg["models"]["baseline"])
    dq = dynamic_quantize(model)
    rows = [measure(model, "baseline fp32", data, cfg, "-"), measure(dq, "baseline dynamic int8", data, cfg, backend)]
    for r in rows:
        r["size_vs_fp32"] = round(r["size_KB"] / rows[0]["size_KB"], 3)
        r["speedup_b1"] = round(rows[0]["latency_b1_ms"] / r["latency_b1_ms"], 2)
        r["speedup_b128"] = round(rows[0]["latency_b128_ms"] / r["latency_b128_ms"], 2)
        r["acc_drop_pp"] = round(100 * (rows[0]["test_acc"] - r["test_acc"]), 2)
        r["quantized_layers"] = "fc1, fc2 (Linear only; Conv2d stays float32)" if "dynamic" in r["variant"] else ""
        print(r)
    write_csv(RES / "dynamic_quant.csv", rows)


if __name__ == "__main__":
    main()
