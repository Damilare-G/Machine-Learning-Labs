"""Task 6: estimate energy and carbon of ONE training run and ONE inference run with CodeCarbon (offline mode)."""
import sys
import time

import torch
import torch.nn.functional as F

import l9core as C


def train_one_run(cfg, data):
    """One training run: BigCNN from scratch, Adam, batch 128, `train_epochs` epoch(s) on the 55k training split."""
    C.set_seeds(cfg["seed"])
    model = C.l8core.BigCNN(); model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X, y = data["train"]
    for ep in range(cfg["energy"]["train_epochs"]):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            opt.zero_grad(); F.cross_entropy(model(X[idx]), y[idx]).backward(); opt.step()
    return model.eval()


def inference_run(model, data, n):
    X = data["test"][0]
    with torch.inference_mode():
        for i in range(n):
            model(X[i % len(X)].unsqueeze(0))


def tracked(name, fn, cfg):
    from codecarbon import OfflineEmissionsTracker
    ec = cfg["energy"]
    tr = OfflineEmissionsTracker(country_iso_code=ec["country_iso_code"], project_name=name, output_dir=str(C.RES / "codecarbon"),
                                 output_file=f"{name}.csv", measure_power_secs=ec["measure_power_secs"], log_level="error",
                                 save_to_file=True)
    t0 = time.perf_counter(); tr.start()
    try:
        result = fn()
    finally:
        kg = tr.stop()
    wall = time.perf_counter() - t0
    d = getattr(tr, "final_emissions_data", None)
    g = lambda k: getattr(d, k, None) if d is not None else None
    kwh = g("energy_consumed")
    return result, {"run": name, "wall_time_s": round(wall, 2), "energy_kWh": kwh, "emissions_kgCO2e": kg,
                    "cpu_energy_kWh": g("cpu_energy"), "ram_energy_kWh": g("ram_energy"), "gpu_energy_kWh": g("gpu_energy"),
                    "cpu_power_W": g("cpu_power"), "ram_power_W": g("ram_power"), "cpu_model": g("cpu_model"),
                    "country": g("country_iso_code") or ec["country_iso_code"]}


def main():
    cfg = C.load_cfg(); C.ensure_dirs(); C.set_seeds(cfg["seed"])
    try:
        import codecarbon
    except ImportError:
        print("CodeCarbon is not installed. Run:  pip install codecarbon   (then rerun this script)"); sys.exit(1)
    print(f"codecarbon {codecarbon.__version__}")
    (C.RES / "codecarbon").mkdir(exist_ok=True)
    data = C.l8core.get_data({"quick": cfg["quick"]})
    n_inf = cfg["energy"]["inference_images"]
    model, tr_row = tracked("training_run", lambda: train_one_run(cfg, data), cfg)
    X, y = data["test"]
    with torch.inference_mode():
        acc = float((model(X).argmax(1) == y).float().mean())
    _, in_row = tracked("inference_run", lambda: inference_run(model, data, n_inf), cfg)
    tr_row["note"] = f"{cfg['energy']['train_epochs']} epoch(s), BigCNN from scratch, test acc afterwards {acc:.4f}"
    in_row["note"] = f"{n_inf} single-sample inferences"
    rows = [tr_row, in_row]
    for r in rows:
        e = r["energy_kWh"]
        r["energy_Wh"] = round(e * 1000, 4) if e is not None else None
        r["emissions_gCO2e"] = round(r["emissions_kgCO2e"] * 1000, 4) if r["emissions_kgCO2e"] is not None else None
    if in_row["energy_kWh"] and tr_row["energy_kWh"]:
        per_inf_j = in_row["energy_kWh"] * 3.6e6 / n_inf
        in_row["energy_per_inference_mJ"] = round(per_inf_j * 1000, 4)
        in_row["gCO2e_per_million_inferences"] = round(in_row["emissions_kgCO2e"] * 1000 / n_inf * 1e6, 3)
        tr_row["inferences_with_same_energy_as_training"] = int(tr_row["energy_kWh"] / (in_row["energy_kWh"] / n_inf))
    C.write_csv(C.RES / "energy_carbon.csv", rows)
    for r in rows:
        print(r)
    print("\nThese are ESTIMATES: CodeCarbon usually cannot read real power on Windows (no RAPL), so it approximates CPU power from the CPU's "
          "TDP and RAM size; it ignores the display, SSD, fans and charger losses; it covers only this process's time window (other "
          "programs add noise); and carbon = energy x the country's AVERAGE grid intensity, not the real-time or marginal intensity.")


if __name__ == "__main__":
    main()
