"""2) Token sayısı: CS336 referansı 327,7M token (TinyStories'in tamamı). Biz 65,5M ile eğittik.

Aynı model, tam TinyStories üzerinde 3 bütçe: 65,5M / 131M / 327,7M token (64 x 256 batch).
LR: lr_sweep'in en iyisi (yoksa 2e-3). Her bütçe ayrı WSD koşusu (düşüş fazı bütçeye göre).
CS336 hedefi: doğrulama kaybı <= 1,45 (onların tokenizer'ı 10k; bpb ile kıyaslamak daha adil).
Kullanım:  python -m ablation.token_scaling
"""
import os

from hsyn.tokenizer import load_tokenizer

from .common import DATA, load, run, save, strip
from .measurement import sample

BUDGETS = [4000, 8000, 20000]   # adım; x 16.384 token


def main():
    lr = (load("lr_sweep") or {}).get("best_lr", 2e-3)
    tok = load_tokenizer(os.path.join(DATA, "tokenizer.json"))
    runs = []
    for steps in BUDGETS:
        r = run(f"tokens_{steps * 16384 // 10**6}M", data="stories_full",
                phase_over={"steps": steps, "lr": lr, "warmup": 100, "decay": 0.25, "snaps": 20})
        out = strip(r)
        out.update({"steps": steps, "lr": lr, "samples": [sample(r["_raw"], tok, "Once upon a time", seed=s) for s in (0, 1)]})
        runs.append(out)
    save("token_scaling", {"runs": runs, "lr": lr, "cs336_target": 1.45})


if __name__ == "__main__":
    main()
