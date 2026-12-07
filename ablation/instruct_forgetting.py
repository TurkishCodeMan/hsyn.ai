"""5) Instruct unutması: talimat ince ayarı hikâye yazmayı ne kadar bozuyor ve nasıl önlenir?

Her snapshot'ta iki kayıp ölçülür:
  stories  hikâye doğrulama kaybı (unutma ölçüsü)
  sft      talimat doğrulamasında yalnızca "Story:" sonrası kayıp (görev ölçüsü)
Varyantlar (hepsi base modelden, aynı token bütçesi 16,4M):
  sft_full         tüm tokenlerde kayıp (ana boru hattı böyle)
  sft_masked       kayıp yalnızca cevapta (hikâyede); istem maskelenir
  sft_replay       maskeli SFT + %20 hikâye verisi (replay)
  midtrain         base'in 3.000. adımından, düşüş fazı %70 hikâye + %30 SFT karışımıyla (CS336 Ders 15)
  midtrain+sft     midtrain sonrası maskeli SFT
Kullanım:  python -m ablation.instruct_forgetting
"""
import json
import os

import torch

from hsyn.data import MixedBatcher
from hsyn.evaluate import loss_on, make_eval_fn
from hsyn.model import HsynAI, ModelConfig

from .common import MAIN_RUNS, batcher, run, save, strip

SFT = {"seq": 512, "batch": 32, "steps": 1000, "lr": 4e-4, "warmup": 30, "decay": 0.3, "snaps": 10}
# base fazının son %25'i (adım 3000-4000, LR 2e-3 -> 2e-4) karışık veriyle tekrar
MID = {"seq": 256, "batch": 64, "steps": 1000, "lr": 2e-3, "warmup": 20, "decay": 1.0, "snaps": 10}


def main():
    log = json.load(open(os.path.join(MAIN_RUNS, "train_log.json")))
    cfg = {**log["config"], "rope_theta": 10_000}
    base_state = torch.load(os.path.join(MAIN_RUNS, "base", "model.pt"))["state"]
    snap3000 = torch.load(os.path.join(MAIN_RUNS, "base", "snap_024.pt"))
    assert snap3000["step"] == 3000, snap3000["step"]
    evals = {"stories": make_eval_fn(batcher("stories_val"), 16, 256),
             "sft": make_eval_fn(batcher("sft_val"), 16, 512)}
    ref = HsynAI(ModelConfig(**cfg)).cuda()
    ref.load_state_dict(base_state)
    reference = {k: f(ref) for k, f in evals.items()}
    print("base:", reference, flush=True)
    del ref

    def go(label, data, init, ph):
        r = run(label, phase_over=ph, data=data, init=init, eval_val="stories_val", extra_evals=evals)
        out = strip(r)
        out["final"] = {k: v[-1] for k, v in r["evals"].items()}
        return out, r["_raw"]

    runs = {}
    runs["sft_full"], _ = go("sft_full", "instruct", base_state, SFT)
    runs["sft_masked"], _ = go("sft_masked", "sft", base_state, SFT)
    runs["sft_replay"], _ = go("sft_replay", MixedBatcher([(batcher("sft"), 0.8), (batcher("stories"), 0.2)]),
                               base_state, SFT)
    runs["midtrain"], mid = go("midtrain", MixedBatcher([(batcher("stories"), 0.7), (batcher("sft"), 0.3)]),
                               snap3000["vec"], MID)
    runs["midtrain+sft"], _ = go("midtrain+sft", "sft", {k: v.clone() for k, v in mid.state_dict().items()}, SFT)
    save("instruct_forgetting", {"reference": reference, "runs": runs,
                                 "note": "Her varyant yeni AdamW ile başlar (optimizer durumu kaydedilmedi)."})


if __name__ == "__main__":
    main()
