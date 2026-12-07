"""Ana boru hattı: base -> long -> instruct, her fazda snapshot'lar (runs/<faz>/snap_XXX.pt).

Kullanım:  python -m scripts.train_main                     (üç faz)
           python -m scripts.train_main --phases long instruct
"""
import argparse
import json
import os

import torch

from hsyn.config import ORDER, PHASES
from hsyn.data import Batcher, load_bin
from hsyn.evaluate import make_eval_fn
from hsyn.model import HsynAI, ModelConfig
from hsyn.train import train_phase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--phases", nargs="+", default=ORDER)
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    meta = json.load(open(os.path.join(a.data, "meta.json")))
    src = {
        "stories": (Batcher(load_bin(f"{a.data}/stories_train.bin")), Batcher(load_bin(f"{a.data}/stories_val.bin"))),
        "instruct": (Batcher(load_bin(f"{a.data}/instruct_train.bin")), Batcher(load_bin(f"{a.data}/instruct_val.bin"))),
    }
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "train_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else {"phases": {}}

    raw = HsynAI(ModelConfig(vocab=meta["vocab"])).cuda()
    first = ORDER.index(a.phases[0])
    if first > 0:  # önceki fazın son ağırlıklarından devam
        raw.load_state_dict(torch.load(os.path.join(a.out, ORDER[first - 1], "model.pt"))["state"])
    log["config"], log["n_params"] = raw.c.to_dict(), raw.n_params()
    print(f"hsyn.ai: {raw.n_params():,} parametre", flush=True)
    model = raw if a.no_compile else torch.compile(raw, dynamic=False)

    for name in a.phases:
        p = PHASES[name]
        train_b, val_b = src[p.data]
        rec = train_phase(model, raw, p, train_b, eval_fn=make_eval_fn(val_b, 16, p.seq),
                          out_dir=os.path.join(a.out, name), save_snaps=True, seed=1000 + ORDER.index(name))
        log["phases"][name] = {"title": p.title, "seq": p.seq, "batch": p.batch, "steps": p.steps,
                               "tokens_per_step": p.seq * p.batch, **rec}
        json.dump(log, open(log_path, "w"), indent=1)
        torch.save({"config": raw.c.to_dict(), "state": raw.state_dict()}, os.path.join(a.out, name, "model.pt"))
    print("Eğitim bitti.", flush=True)


if __name__ == "__main__":
    main()
