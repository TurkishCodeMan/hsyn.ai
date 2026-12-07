"""Ablasyonların ortak altyapısı: kısa koşu ayarı, model kurma, tek koşu, sonuç kaydı.

Her ablasyon aynı "kısa koşu" üzerinde tek bir şeyi değiştirir (CS336 Ödev 1, bölüm 7):
  1.000 adım x 64 x 256 = 16,4M token, WSD, AdamW, ana modelle aynı mimari.
Sonuçlar ablation/results/<deney>.json dosyasına yazılır; ablation/report.py bunları sayfaya taşır.
"""
import copy
import json
import math
import os
import time

# sunucu paylaşımlı: CPU iş parçacıklarını sınırla (derleyici + tokenizer + torch)
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
os.environ.setdefault("RAYON_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import torch
import torch._dynamo

from hsyn.config import PhaseConfig
from hsyn.data import Batcher, load_bin, load_mask
from hsyn.evaluate import bits_per_byte, make_eval_fn
from hsyn.model import HsynAI, ModelConfig
from hsyn.train import train_phase

torch._dynamo.config.cache_size_limit = 64
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "ablation", "runs")          # ağır çıktılar (git dışı)
RESULTS = os.path.join(ROOT, "ablation", "results")    # küçük JSON sonuçlar (git içi)
MAIN_RUNS = os.path.join(ROOT, "runs")

SHORT = PhaseConfig("short", "Kısa koşu", "stories", seq=256, batch=64, steps=1000, lr=2e-3,
                    warmup=50, decay=0.25, snaps=10, theta=10_000)
DIVERGE = 9.5   # ln(8192) ≈ 9.01: rastgele tahminin üstüne çıkan kayıp = ıraksama


def meta():
    return json.load(open(os.path.join(DATA, "meta.json")))


_cache = {}


def batcher(name):
    """stories | stories_full | stories_val | instruct | instruct_val | sft | sft_val"""
    if name not in _cache:
        files = {"stories": "stories_train", "stories_full": "stories_full_train", "stories_val": "stories_val",
                 "instruct": "instruct_train", "instruct_val": "instruct_val", "sft": "sft_train", "sft_val": "sft_val"}
        f = os.path.join(DATA, files[name])
        mask = load_mask(f + ".mask") if name.startswith("sft") else None
        _cache[name] = Batcher(load_bin(f + ".bin"), mask)
    return _cache[name]


def stories_bytes_per_token():
    m = meta()
    return m["stories_val_bytes"] / m["stories_val"]


def bpb(loss):
    """Hikâye doğrulama kaybını bits-per-byte'a çevirir (meta'da bayt sayısı yoksa None)."""
    m = meta()
    if "stories_val_bytes" not in m:
        return None
    return bits_per_byte(loss, m["stories_val"], m["stories_val_bytes"])


def build(compile=True, **over):
    torch.manual_seed(0)
    torch._dynamo.reset()
    raw = HsynAI(ModelConfig(vocab=meta()["vocab"], **over)).cuda()
    return raw, (torch.compile(raw, dynamic=False) if compile else raw)


def phase(**over):
    p = copy.deepcopy(SHORT)
    for k, v in over.items():
        setattr(p, k, v)
    return p


def run(label, model_over=None, phase_over=None, data="stories", init=None, eval_val="stories_val",
        save_snaps=False, diverge=True, seed=0, compile=True, extra_evals=None):
    """Tek koşu. Dönüş: kayıt + son doğrulama kaybı + bpb.
    init: başlangıç state_dict'i ya da düz vektör. extra_evals: {ad: eval_fn}, her snapshot'ta ölçülür -> rec["evals"]."""
    raw, model = build(compile, **(model_over or {}))
    if init is not None:
        if isinstance(init, torch.Tensor):
            raw.load_flat(init.cuda())
        else:
            raw.load_state_dict(init)
    p = phase(name=label, **(phase_over or {}))
    src = batcher(data) if isinstance(data, str) else data
    ev = make_eval_fn(batcher(eval_val), 16, min(p.seq, 256 if eval_val == "stories_val" else p.seq))
    hist = {k: [] for k in (extra_evals or {})}

    def ev_all(m):
        for k, f in (extra_evals or {}).items():
            hist[k].append(f(m))
        return ev(m)
    out = os.path.join(RUNS, label) if save_snaps else None
    t0 = time.time()
    rec = train_phase(model, raw, p, src, eval_fn=ev_all, out_dir=out, save_snaps=save_snaps, seed=1000 + seed,
                      diverge_at=DIVERGE if diverge else None, print_every=0)
    final = rec["snapshots"][-1]["val_loss"] if not rec["diverged"] else float("nan")
    rec["evals"] = hist
    rec.update({"label": label, "model": raw.c.to_dict(), "n_params": raw.n_params(),
                "final_val": final, "final_bpb": bpb(final) if eval_val == "stories_val" and math.isfinite(final) else None})
    print(f"  {label:34s} val {final:.4f}  {'IRAKSADI' if rec['diverged'] else ''}  {time.time() - t0:.0f} sn", flush=True)
    rec["_raw"] = raw
    return rec


def strip(rec):
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name + ".json")
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: None)
    print("Yazıldı:", path)


def load(name, default=None):
    path = os.path.join(RESULTS, name + ".json")
    return json.load(open(path)) if os.path.exists(path) else default
