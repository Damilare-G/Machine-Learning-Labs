"""Task 1: train the oversized baseline CNN (~1M parameters); record accuracy, parameters, size, latency."""
from l7core import (BigCNN, MODELS, RES, describe, ensure_dirs, evaluate, get_data, load_cfg, save_model,
                    set_seeds, train, write_csv)


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    model = BigCNN()
    hist = train(model, data, cfg["baseline"]["epochs"], cfg["baseline"]["lr"], cfg["data"]["batch_size"],
                 cfg["seed"], tag="baseline")
    save_model(model, MODELS / "baseline.pt")
    _, test_acc = evaluate(model, *data["test"])
    row = describe(model, "baseline (BigCNN)", cfg, test_acc)
    write_csv(RES / "baseline.csv", [row])
    write_csv(RES / "baseline_history.csv", hist)
    print(row)


if __name__ == "__main__":
    main()
