"""Ana boru hattının snapshot'larından kayıp yüzeylerini çıkarır -> web/data/landscapes.{json,js}.

Kullanım:  python -m scripts.build_landscape --grid 41
"""
import argparse
import json
import os
import time

import torch

from hsyn.config import EVAL, OPT, ORDER, PHASES
from hsyn.data import Batcher, load_bin
from hsyn.evaluate import fixed_batch
from hsyn.landscape import load_snapshots, measure
from hsyn.model import HsynAI, ModelConfig


def write_js(path_json, obj, var="HSYN_LANDSCAPES"):
    json.dump(obj, open(path_json, "w"))
    with open(path_json[:-5] + ".js", "w") as f:
        f.write(f"window.{var} = " + json.dumps(obj) + ";\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="web/data")
    ap.add_argument("--grid", type=int, default=41)
    ap.add_argument("--phases", nargs="+", default=ORDER)
    a = ap.parse_args()
    log = json.load(open(os.path.join(a.runs, "train_log.json")))
    model = HsynAI(ModelConfig(**log["config"])).cuda().eval()
    val = {"stories": Batcher(load_bin(f"{a.data}/stories_val.bin")),
           "instruct": Batcher(load_bin(f"{a.data}/instruct_val.bin"))}
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "landscapes.json")
    result = json.load(open(out_path)) if os.path.exists(out_path) else {}

    for name in a.phases:
        t0, p, ph = time.time(), PHASES[name], log["phases"][name]
        model.set_rope_theta(p.theta)
        n, T = EVAL[name]
        x, y, _ = fixed_batch(val[p.data], n, T, seed=7)
        d = measure(model, load_snapshots(os.path.join(a.runs, name)), x, y, grid=a.grid, label=name)
        tps = ph["tokens_per_step"]
        d.update({
            "title": ph["title"],
            "eval": {"seq_len": T, "windows": n},
            "curve": [[r[0] * tps, r[1]] for r in ph["train"]],
            "stats": {"steps": ph["steps"], "tokens": ph["tokens"], "seconds": ph["seconds"],
                      "seq": ph["seq"], "final_val": ph["snapshots"][-1]["val_loss"]},
        })
        result[name] = d
        print(f"[{name}] düzlem payı {d['plane_share']:.1%}, {time.time() - t0:.0f} sn", flush=True)
        torch.cuda.empty_cache()

    meta = result.get("_meta", {})
    meta.update({"n_params": log["n_params"], "config": log["config"], "order": [k for k in ORDER if k in result],
                 "phases_cfg": {k: {kk: vv for kk, vv in PHASES[k].to_dict().items() if kk not in ("name", "title", "extra")}
                                for k in ORDER},
                 "opt": OPT, "eval": EVAL, "grid": a.grid,
                 "data": json.load(open(os.path.join(a.data, "meta.json")))})
    result["_meta"] = meta
    write_js(out_path, result)
    print("Yazıldı:", out_path)


if __name__ == "__main__":
    main()
