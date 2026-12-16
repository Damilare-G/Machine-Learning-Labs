"""Task 4: export to ONNX, validate against PyTorch (max |diff| < 1e-4 on real test images), run in ONNX Runtime, time it."""
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from l8core import OUT, RES, ensure_dirs, get_data, latency_ms, load_cfg, load_model, set_seeds, write_csv


def ort_latency(sess, batch, runs, warmup=5):
    x = np.random.randn(batch, 1, 28, 28).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); sess.run(None, {"input": x}); ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000


def ort_accuracy(sess, X, y, bs=1000):
    correct = 0
    for i in range(0, len(X), bs):
        out = sess.run(None, {"input": X[i:i + bs].numpy()})[0]
        correct += int((out.argmax(1) == y[i:i + bs].numpy()).sum())
    return correct / len(X)


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    oc, lat = cfg["onnx"], cfg["latency"]
    Xc = data["test"][0][:oc["check_images"]]
    rows = []
    for tag in ("baseline", "pruned", "distilled"):
        model = load_model(cfg["models"][tag])
        path = OUT / f"{tag}.onnx"
        torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(path), input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=oc["opset"])
        onnx.checker.check_model(onnx.load(str(path)))                 # structural validation
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = model(Xc).numpy()
        got = sess.run(None, {"input": Xc.numpy()})[0]
        diff = float(np.abs(ref - got).max())
        agree = float((ref.argmax(1) == got.argmax(1)).mean())
        row = {"model": tag, "checkpoint": cfg["models"][tag], "onnx_opset": oc["opset"], "onnx_size_KB": round(path.stat().st_size / 1024, 1),
               "check_images": len(Xc), "max_abs_diff": f"{diff:.3e}", "tolerance": f"{oc['tolerance']:.0e}",
               "within_tolerance": diff < oc["tolerance"], "argmax_agreement": agree,
               "ort_test_acc": round(ort_accuracy(sess, *data["test"]), 4),
               "pytorch_b1_ms": round(latency_ms(model, 1, lat["runs_batch1"], lat["warmup"]), 4),
               "ort_b1_ms": round(ort_latency(sess, 1, lat["runs_batch1"], lat["warmup"]), 4),
               "pytorch_b128_ms": round(latency_ms(model, 128, lat["runs_batch128"], lat["warmup"]), 4),
               "ort_b128_ms": round(ort_latency(sess, 128, lat["runs_batch128"], lat["warmup"]), 4),
               "ort_version": ort.__version__, "onnx_version": onnx.__version__}
        rows.append(row)
        print(row)

        if tag == "baseline":                                           # extra: ONNX Runtime INT8 weights (MatMul/Gemm)
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic
                qpath = OUT / "baseline_int8.onnx"
                quantize_dynamic(str(path), str(qpath), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
                qs = ort.InferenceSession(str(qpath), providers=["CPUExecutionProvider"])
                rows.append({"model": "baseline ORT int8 (MatMul/Gemm weights)", "onnx_size_KB": round(qpath.stat().st_size / 1024, 1),
                             "ort_test_acc": round(ort_accuracy(qs, *data["test"]), 4),
                             "ort_b1_ms": round(ort_latency(qs, 1, lat["runs_batch1"], lat["warmup"]), 4),
                             "ort_b128_ms": round(ort_latency(qs, 128, lat["runs_batch128"], lat["warmup"]), 4)})
                print(rows[-1])
            except Exception as e:
                print("ORT int8 extra skipped:", type(e).__name__, str(e)[:120])
    write_csv(RES / "onnx_validation.csv", rows)
    ok = all(r.get("within_tolerance", True) for r in rows)
    print("ALL ONNX OUTPUTS WITHIN TOLERANCE" if ok else "WARNING: some ONNX outputs exceed tolerance")


if __name__ == "__main__":
    main()
