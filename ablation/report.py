"""ablation/results/*.json -> web/ablation/data/{results,arch}.js (sayfanın okuduğu veriler).

Ağır alanlar inceltilir: eğitim eğrileri en fazla 250 noktaya örneklenir, model ayarları kısaltılır.
Kullanım:  python -m ablation.report
"""
import json
import math
import os

from hsyn.evaluate import bits_per_byte

from .common import RESULTS, ROOT, meta

OUT = os.path.join(ROOT, "web", "ablation", "data")
NAMES = ["lr_sweep", "token_scaling", "batch_size", "measurement", "instruct_forgetting",
         "long_context", "stability", "width_lr", "architecture"]
CAP = 15.0   # yüzey ızgarasında kayıp üst sınırı (rastgele tahmin ln 8192 ≈ 9,0)
SHORT = {"baseline": "Temel", "no_norm": "Norm yok", "no_norm_lowlr": "Norm yok · düşük LR",
         "post_norm": "Post-norm", "nope": "NoPE", "silu": "SiLU"}


def thin(rows, n=250):
    if len(rows) <= n:
        return rows
    k = math.ceil(len(rows) / n)
    return rows[::k] + ([rows[-1]] if (len(rows) - 1) % k else [])


def bpb(loss):
    m = meta()
    if loss is None or not isinstance(loss, (int, float)) or not math.isfinite(loss) or "stories_val_bytes" not in m:
        return None
    return bits_per_byte(loss, m["stories_val"], m["stories_val_bytes"])


def slim_run(r):
    r = dict(r)
    r["train"] = [[row[0], row[1], row[3]] for row in thin(r.get("train", []))]   # adım, kayıp, grad norm
    r["snapshots"] = [[s["step"], s["val_loss"]] for s in r.get("snapshots", [])]
    ph = r.pop("phase", {})
    r["cfg"] = {k: ph.get(k) for k in ("lr", "batch", "seq", "steps", "warmup", "decay", "z_loss", "theta")}
    mo = r.pop("model", {})
    r["arch"] = {k: mo.get(k) for k in ("dim", "layers", "heads", "ffn", "norm", "norm_pos", "pos", "ffn_type", "qk_norm")}
    if r.get("final_bpb") is None:
        r["final_bpb"] = bpb(r.get("final_val"))
    return r


def slim(obj):
    if isinstance(obj, dict):
        if "train" in obj and "snapshots" in obj:
            return slim_run(obj)
        return {k: slim(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [slim(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_js(name, var, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        f.write(f"window.{var} = " + json.dumps(obj, separators=(",", ":"), allow_nan=False) + ";\n")
    print("Yazıldı:", os.path.join(OUT, name), f"{os.path.getsize(os.path.join(OUT, name)) / 1024:.0f} KB")


def clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def main():
    res = {}
    for n in NAMES:
        p = os.path.join(RESULTS, n + ".json")
        if os.path.exists(p):
            res[n] = slim(json.load(open(p)))
    m = meta()
    res["_meta"] = {"vocab": m["vocab"], "stories_val_bytes_per_token": m.get("stories_val_bytes", 0) / m["stories_val"],
                    "short_run": {"steps": 1000, "batch": 64, "seq": 256, "tokens": 1000 * 64 * 256, "lr": 2e-3}}
    write_js("results.js", "HSYN_ABL", clean(res))

    lp = os.path.join(RESULTS, "arch_landscapes.json")
    if os.path.exists(lp):
        lands = json.load(open(lp))
        runs = {r["variant"]: r for r in json.load(open(os.path.join(RESULTS, "architecture.json")))["runs"]}
        for k, d in lands.items():
            if k.startswith("_"):
                continue
            d["stats"]["n_params"] = runs.get(k, {}).get("n_params")
            raw_max = max(max(row) for row in d["loss"])
            d["loss_max_raw"] = raw_max
            d["loss"] = [[min(v, CAP) for v in row] for row in d["loss"]]   # patlayan bölgeler renk ölçeğini ezmesin
            d["curve"] = thin(d["curve"])
        lands["_meta"]["short"] = SHORT
        write_js("arch.js", "HSYN_ARCH", clean(lands))


if __name__ == "__main__":
    main()
