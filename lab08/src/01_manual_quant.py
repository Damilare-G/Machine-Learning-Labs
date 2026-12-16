"""Task 1: quantize weight tensors by hand (symmetric, zero-point 0) at 8/4/2 bits, per-tensor vs per-channel; MSE.
scale = max|W| / qmax with qmax = 2^(bits-1)-1  (127, 7, 1). q = clamp(round(W/scale), -qmax, qmax); W_hat = q*scale."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from l8core import RES, ensure_dirs, evaluate, get_data, load_cfg, load_model, set_seeds, write_csv


def quantize_symmetric(W, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:                                   # one scale per OUTPUT channel (dim 0)
        amax = W.abs().flatten(1).amax(dim=1).view(-1, *([1] * (W.ndim - 1)))
    else:
        amax = W.abs().max()
    scale = torch.clamp(amax / qmax, min=1e-12)
    q = torch.clamp(torch.round(W / scale), -qmax, qmax)
    return q.to(torch.int8), scale, q * scale          # int codes, scale(s), reconstruction


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    model = load_model(cfg["models"]["baseline"])
    weights = {n: p.detach() for n, p in model.named_parameters() if n.endswith("weight")}
    rows = []
    for name, W in weights.items():
        for bits in cfg["manual"]["bits"]:
            for per_channel in (False, True):
                q, scale, W_hat = quantize_symmetric(W, bits, per_channel)
                mse = float(((W - W_hat) ** 2).mean())
                power = float((W ** 2).mean())
                rows.append({"tensor": name, "shape": tuple(W.shape), "bits": bits,
                             "scaling": "per-channel" if per_channel else "per-tensor",
                             "levels": 2 * (2 ** (bits - 1) - 1) + 1, "n_scales": scale.numel(),
                             "max_abs_W": round(float(W.abs().max()), 6), "mse": f"{mse:.4e}",
                             "relative_mse": f"{mse / power:.4e}", "sqnr_dB": round(10 * torch.log10(torch.tensor(power / max(mse, 1e-30))).item(), 2),
                             "zero_codes_%": round(100 * float((q == 0).float().mean()), 1)})
    write_csv(RES / "manual_quant_error.csv", rows)
    for r in rows:
        if r["tensor"] == "fc1.weight":
            print(r["tensor"], r["bits"], r["scaling"], "MSE", r["mse"], "rel", r["relative_mse"])

    # accuracy when EVERY weight tensor is replaced by its quantize->dequantize version (biases stay float)
    base_acc = evaluate(model, *data["test"])
    acc_rows = [{"bits": "float32", "scaling": "-", "test_acc": round(base_acc, 4)}]
    for bits in cfg["manual"]["bits"]:
        for per_channel in (False, True):
            m = load_model(cfg["models"]["baseline"])
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if n.endswith("weight"):
                        p.copy_(quantize_symmetric(p.detach(), bits, per_channel)[2])
            acc_rows.append({"bits": bits, "scaling": "per-channel" if per_channel else "per-tensor",
                             "test_acc": round(evaluate(m, *data["test"]), 4)})
            print(acc_rows[-1])
    write_csv(RES / "manual_quant_accuracy.csv", acc_rows)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    names = list(weights)
    for a, bits in zip(ax, (8, 4)):
        for sc, st in (("per-tensor", "o-"), ("per-channel", "s--")):
            ys = [float(next(r["mse"] for r in rows if r["tensor"] == n and r["bits"] == bits and r["scaling"] == sc)) for n in names]
            a.plot(names, ys, st, label=sc)
        a.set_yscale("log"); a.set(title=f"{bits}-bit weight MSE", ylabel="MSE (log)"); a.grid(alpha=.3); a.legend()
        a.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(RES / "manual_quant_mse.png", dpi=150)
    print("wrote results/manual_quant_mse.png")


if __name__ == "__main__":
    main()
