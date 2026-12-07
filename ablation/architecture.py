"""Bize özel: mimari ablasyonları + her birinin loss landscape'i.

CS336 Ödev 1 (7.3) dört mimari ablasyon ister. Biz kayıp eğrisine ek olarak her varyantın
eğitim yolunu ve çevresindeki kayıp yüzeyini de ölçüyoruz (ana sayfadaki 3B görüntüleyiciyle aynı yöntem).
  baseline    pre-norm RMSNorm + RoPE + SwiGLU (ana model)
  no_norm     tüm RMSNorm'lar kaldırıldı (aynı LR ve düşük LR)
  post_norm   x = Norm(x + f(x)), orijinal Transformer
  nope        pozisyon kodlaması yok; nedensel maske tek pozisyon sinyali
  silu        kapısız SiLU FFN, d_ff = 4d = 1536 (SwiGLU ile parametre eşit)
Kullanım:  python -m ablation.architecture [--grid 41] [--only nope ...]
"""
import argparse
import json
import os
import shutil

import torch

from hsyn.evaluate import fixed_batch
from hsyn.landscape import load_snapshots, measure

from .common import RESULTS, RUNS, batcher, run, save, strip

VARIANTS = {
    "baseline": ("Temel (pre-norm RMSNorm, RoPE, SwiGLU)", {}, {}),
    "no_norm": ("RMSNorm yok", {"norm": "none"}, {}),
    "no_norm_lowlr": ("RMSNorm yok, LR 5e-4", {"norm": "none"}, {"lr": 5e-4}),
    "post_norm": ("Post-norm", {"norm_pos": "post"}, {}),
    "nope": ("NoPE (pozisyon kodlaması yok)", {"pos": "nope"}, {}),
    "silu": ("SiLU FFN (d_ff = 4d)", {"ffn_type": "silu", "ffn": 1536}, {}),
}
SNAPS = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=41)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    lpath = os.path.join(RESULTS, "arch_landscapes.json")
    lands = json.load(open(lpath)) if os.path.exists(lpath) else {}
    prev = json.load(open(os.path.join(RESULTS, "architecture.json"))) if os.path.exists(os.path.join(RESULTS, "architecture.json")) else {"runs": []}
    runs = {r["variant"]: r for r in prev["runs"]}
    x, y, _ = fixed_batch(batcher("stories_val"), 16, 256, seed=7)
    for name, (title, mo, po) in VARIANTS.items():
        if a.only and name not in a.only:
            continue
        rec = run(f"arch_{name}", model_over=mo, phase_over={"snaps": SNAPS, **po}, save_snaps=True, compile=True)
        raw = rec["_raw"]
        r = strip(rec)
        r.update({"variant": name, "title": title})
        runs[name] = r
        snaps = load_snapshots(os.path.join(RUNS, f"arch_{name}"))
        if len(snaps) >= 3:
            d = measure(raw.eval(), snaps, x, y, grid=a.grid, label=name)
            tps = r["phase"]["seq"] * r["phase"]["batch"]
            d.update({"title": title, "label": title, "eval": {"seq_len": 256, "windows": 16},
                      "curve": [[row[0] * tps, row[1]] for row in r["train"]],
                      "stats": {"steps": r["phase"]["steps"], "tokens": r["tokens"], "seconds": r["seconds"],
                                "seq": 256, "final_val": r["final_val"], "diverged": r["diverged"]}})
            lands[name] = d
            print(f"[{name}] düzlem payı {d['plane_share']:.1%}", flush=True)
        shutil.rmtree(os.path.join(RUNS, f"arch_{name}"), ignore_errors=True)   # snapshot'lar ~1 GB
        del raw, rec
        torch.cuda.empty_cache()
        save("architecture", {"runs": [runs[k] for k in VARIANTS if k in runs]})
        lands["_meta"] = {"order": [k for k in VARIANTS if k in lands], "grid": a.grid,
                          "labels": {k: VARIANTS[k][0] for k in VARIANTS}}
        json.dump(lands, open(lpath, "w"))


if __name__ == "__main__":
    main()
