"""Task 4: knowledge distillation. Teacher = the oversized baseline, student = SmallCNN (~100k params).
loss = alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(teacher-vs-student at temperature T); T=4, alpha=0.5.
Student trained WITH and WITHOUT the teacher, same init/data order, several seeds."""
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn.functional as F

from l7core import (MODELS, RES, SmallCNN, compute_logits, describe, ensure_dirs, evaluate, get_data, load_cfg,
                    load_model, save_model, set_seeds, train, write_csv)


def make_distill_loss(teacher_logits, T, alpha, direction):
    def fn(out, yb, idx):
        t = teacher_logits[idx]
        ce = F.cross_entropy(out, yb)
        ls, lt = F.log_softmax(out / T, dim=1), F.log_softmax(t / T, dim=1)
        if direction == "teacher_student":                    # KL(teacher || student): standard (Hinton et al.)
            kl = F.kl_div(ls, lt, reduction="batchmean", log_target=True)
        else:                                                 # KL(student || teacher): literal reading of the manual
            kl = (ls.exp() * (ls - lt)).sum(dim=1).mean()
        return alpha * ce + (1 - alpha) * T * T * kl
    return fn


def main():
    cfg = load_cfg()
    ensure_dirs()
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    dc, bs = cfg["distillation"], cfg["data"]["batch_size"]
    teacher = load_model(MODELS / "baseline.pt")
    _, teacher_acc = evaluate(teacher, *data["test"])
    teacher_logits = compute_logits(teacher, data["train"][0])     # fixed data -> compute once
    print(f"teacher test acc {teacher_acc:.4f}")
    loss_distill = make_distill_loss(teacher_logits, dc["temperature"], dc["alpha"], dc["kl_direction"])

    runs, curves = [], {}
    for seed in dc["seeds"]:
        for mode in ("plain", "distilled"):
            print(f"\n=== student {mode}, seed {seed}")
            set_seeds(seed)
            student = SmallCNN()                                  # same initialisation for both modes
            hist = train(student, data, dc["student_epochs"], dc["lr"], bs, seed,
                         loss_fn=loss_distill if mode == "distilled" else None, tag=f"{mode} s{seed}")
            _, acc = evaluate(student, *data["test"])
            runs.append({"seed": seed, "mode": mode, "test_acc": round(acc, 4), "final_val_acc": round(hist[-1]["val_acc"], 4)})
            print(runs[-1])
            if seed == dc["seeds"][0]:
                curves[mode] = hist
                save_model(student, MODELS / f"student_{mode}.pt")
    write_csv(RES / "distillation_runs.csv", runs)

    summary = []
    for mode in ("plain", "distilled"):
        accs = [r["test_acc"] for r in runs if r["mode"] == mode]
        m = load_model(MODELS / f"student_{mode}.pt")
        row = describe(m, f"student {mode}", cfg, accs[0])
        row.update({"test_acc_mean": round(statistics.mean(accs), 4),
                    "test_acc_std": round(statistics.stdev(accs), 4) if len(accs) > 1 else 0.0, "n_seeds": len(accs)})
        summary.append(row)
    tr = describe(teacher, "teacher (baseline BigCNN)", cfg, teacher_acc)
    tr.update({"test_acc_mean": round(teacher_acc, 4), "test_acc_std": 0.0, "n_seeds": 1})
    summary.append(tr)
    write_csv(RES / "distillation_summary.csv", summary)

    plt.figure(figsize=(6.5, 4.5))
    for mode, h in curves.items():
        plt.plot([r["epoch"] for r in h], [100 * r["val_acc"] for r in h], "o-", label=f"student {mode}")
    plt.axhline(100 * teacher_acc, color="gray", ls=":", label="teacher (test)")
    plt.xlabel("epoch"); plt.ylabel("validation accuracy (%)"); plt.grid(alpha=.3); plt.legend()
    plt.title(f"Student with/without distillation (T={dc['temperature']}, alpha={dc['alpha']})")
    plt.tight_layout()
    plt.savefig(RES / "distillation_curves.png", dpi=150)
    print("wrote results/distillation_curves.png")


if __name__ == "__main__":
    main()
