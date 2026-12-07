"""6) Uzun bağlam: gerçekten 1.024 tokeni kullanıyor muyuz? Dürüst ölçüm.

Pozisyona göre kayıp (0..2047) dört model için:
  base θ=10k           yalnızca 256 tokenle eğitildi
  base θ=100k          ince ayar olmadan sadece θ değişti
  long θ=100k          ana boru hattı (1.024 tokenle 600 adım)
  long θ=10k (naif)    aynı uzatma, θ büyütülmeden
Ayrıca veri istatistiği: TinyStories hikâyeleri kaç token? Belge içi uzaklık 256'yı ne sıklıkla geçer?
Pencere 1.024 olsa da hikâyeler kısaysa model uzun bağımlılık öğrenmez; bu ölçüm bunu açıkça gösterir.
Kullanım:  python -m ablation.long_context
"""
import json
import os

import numpy as np
import torch

from hsyn.evaluate import per_position_loss
from hsyn.model import HsynAI, ModelConfig

from .common import DATA, MAIN_RUNS, batcher, meta, run, save, strip

T, BIN = 2048, 32


def binned(v):
    v = np.array(v)
    return [round(float(v[i:i + BIN].mean()), 4) for i in range(0, len(v), BIN)]


def doc_stats():
    arr = np.fromfile(os.path.join(DATA, "stories_val.bin"), dtype=np.uint16)
    ends = np.where(arr == meta()["eot"])[0]
    lens = np.diff(np.concatenate([[-1], ends]))
    pos = np.concatenate([np.arange(n) for n in lens])          # her tokenin belge içi pozisyonu
    return {"mean": float(lens.mean()), "median": float(np.median(lens)), "p90": float(np.percentile(lens, 90)),
            "p99": float(np.percentile(lens, 99)), "max": int(lens.max()),
            "frac_pos_over": {str(k): float((pos >= k).mean()) for k in (128, 256, 512, 1024)},
            "hist": np.histogram(lens, bins=32, range=(0, 1024))[0].tolist()}


def load(name, cfg):
    m = HsynAI(ModelConfig(**cfg)).cuda()
    m.load_state_dict(torch.load(os.path.join(MAIN_RUNS, name, "model.pt"))["state"])
    return m


def main():
    cfg = json.load(open(os.path.join(MAIN_RUNS, "train_log.json")))["config"]
    val = batcher("stories_val")
    curves = {}
    base = load("base", cfg)
    for theta in (10_000, 100_000):
        base.set_rope_theta(theta)
        curves[f"base θ={theta // 1000}k"] = binned(per_position_loss(base, val, T, n=32))
    long = load("long", cfg)
    long.set_rope_theta(100_000)
    curves["long θ=100k (ana)"] = binned(per_position_loss(long, val, T, n=32))
    del long
    # naif uzatma: aynı long fazı, θ 10k kalır
    rec = run("long_naive_theta10k", init=base.state_dict(), phase_over={
        "seq": 1024, "batch": 16, "steps": 600, "lr": 4e-4, "warmup": 30, "decay": 0.3, "snaps": 5, "theta": 10_000})
    curves["long θ=10k (naif)"] = binned(per_position_loss(rec["_raw"], val, T, n=32))
    save("long_context", {"curves": curves, "T": T, "bin": BIN, "trained": {"base": 256, "long": 1024},
                          "docs": doc_stats(), "naive_run": strip(rec)})


if __name__ == "__main__":
    main()
