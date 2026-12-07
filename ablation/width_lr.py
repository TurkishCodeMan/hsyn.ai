"""8) Ölçekleme: genişlik büyüdükçe en iyi LR nasıl değişir? (DeepSeek tarzı ampirik uyum)

muP, LR'yi genişliğe göre teorik olarak aktarır; ama CS336 Ders 11'e göre RMSNorm kazançları ve
güçlü weight decay (bizde ikisi de var) muP aktarımını bozar. DeepSeek LLM bunun yerine
küçük modellerde LR'yi tarayıp en iyi LR ~ a * N^b uydurur. Biz de aynısını yapıyoruz:
d = 192 / 384 / 768 (baş boyutu 64 sabit, d_ff = 8/3 d), her biri için LR taraması.
Kullanım:  python -m ablation.width_lr
"""
import math

from .common import run, save, strip

WIDTHS = [192, 384, 768]
LRS = [5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2]


def fit(points):
    """log(lr*) = log a + b log N  (en küçük kareler)"""
    xs, ys = [math.log(n) for n, _ in points], [math.log(l) for _, l in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return math.exp(my - b * mx), b


def main():
    runs, best = [], []
    for d in WIDTHS:
        mo = {"dim": d, "heads": d // 64, "ffn": int(8 / 3 * d / 64 + 0.5) * 64}
        mine = []
        for lr in LRS:
            r = strip(run(f"w{d}_lr_{lr:g}", model_over=mo, phase_over={"lr": lr}))
            r.update({"dim": d, "lr": lr, "non_emb": None})
            mine.append(r)
        ok = [r for r in mine if not r["diverged"]]
        b = min(ok, key=lambda r: r["final_val"])
        n = b["n_params"] - b["model"]["vocab"] * d                 # gömme dışı parametre
        for r in mine:
            r["non_emb"] = n
        best.append({"dim": d, "non_emb": n, "lr": b["lr"], "val": b["final_val"]})
        runs += mine
    a, bexp = fit([(x["non_emb"], x["lr"]) for x in best])
    save("width_lr", {"runs": runs, "best": best, "fit": {"a": a, "b": bexp}, "lrs": LRS, "widths": WIDTHS})


if __name__ == "__main__":
    main()
