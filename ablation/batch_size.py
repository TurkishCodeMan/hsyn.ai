"""3) Batch boyutu taraması: aynı token bütçesi (16,4M), farklı batch.

Batch büyüdükçe adım sayısı azalır. İki LR kuralı karşılaştırılır:
  sabit  : her batch için 2e-3
  karekök: lr = 2e-3 * sqrt(B / 64)  (Adam için yaygın kural; Malladi vd. 2022)
Kritik batch boyutunun üstünde daha fazla batch, aynı token ile daha kötü kayıp demektir (CS336 Ders 9).
Kullanım:  python -m ablation.batch_size
"""
import math

from .common import run, save, strip

TOKENS = 1000 * 64 * 256
BATCHES = [16, 32, 64, 128, 256]


def main():
    runs = []
    for rule in ("sabit", "karekök"):
        for B in BATCHES:
            steps = TOKENS // (B * 256)
            lr = 2e-3 if rule == "sabit" else 2e-3 * math.sqrt(B / 64)
            r = strip(run(f"bs_{B}_{rule}", phase_over={"batch": B, "steps": steps, "lr": lr,
                                                       "warmup": max(10, steps // 20)}))
            r.update({"batch": B, "rule": rule, "lr": lr, "steps": steps})
            runs.append(r)
    save("batch_size", {"runs": runs, "tokens": TOKENS})


if __name__ == "__main__":
    main()
