"""1) Öğrenme oranı taraması: en az bir koşu ıraksayana kadar LR'yi büyüt.

CS336 Ödev 1 (7.2): "LR'yi ıraksama sınırına kadar tara; en iyi LR genellikle sınırın hemen altındadır."
Ana model 2e-3 ile eğitildi; bu tarama o seçimin ne kadar iyi olduğunu sınar.
Kullanım:  python -m ablation.lr_sweep
"""
from .common import run, save, strip

GRID = [5e-4, 1e-3, 2e-3, 3e-3, 4e-3, 6e-3, 8e-3, 1.2e-2, 1.6e-2, 2.4e-2, 3.2e-2]


def main():
    runs = []
    lrs = list(GRID)
    while lrs:
        lr = lrs.pop(0)
        r = strip(run(f"lr_{lr:g}", phase_over={"lr": lr}))
        r["lr"] = lr
        runs.append(r)
        if not lrs and not any(x["diverged"] for x in runs) and lr < 1.0:
            lrs.append(lr * 2)                      # henüz ıraksayan yok: büyütmeye devam
    ok = [r for r in runs if not r["diverged"]]
    best = min(ok, key=lambda r: r["final_val"])
    first_div = next((r["lr"] for r in runs if r["diverged"]), None)
    save("lr_sweep", {"runs": runs, "best_lr": best["lr"], "best_val": best["final_val"],
                      "first_diverged_lr": first_div, "main_lr": 2e-3})


if __name__ == "__main__":
    main()
