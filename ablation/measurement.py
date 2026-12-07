"""4) Ölçüm: sıkıştırma oranı, bits-per-byte ve 256+ tokenlik örnekler.

  bayt/token : tokenizer'ın verimi (CS336 Ders 1; GPT-2 BPE İngilizcede ~4,5)
  bpb        : kayıp * token / (bayt * ln 2) -> tokenizer'dan bağımsız, farklı sözlüklerle kıyaslanabilir
  örnekler   : her fazın modelinden 256 token (EOT'da durmadan; belge sınırı <|endoftext|> ile gösterilir)
Kullanım:  python -m ablation.measurement
"""
import json
import math
import os

import torch

from hsyn.data import stream_stories, stream_instruct
from hsyn.evaluate import fixed_batch, loss_on
from hsyn.model import HsynAI, ModelConfig
from hsyn.tokenizer import EOT, compression_ratio, load_tokenizer

from .common import DATA, MAIN_RUNS, batcher, save

PROMPTS = {
    "base": "Once upon a time",
    "long": "Once upon a time",
    "instruct": "Words: rabbit, garden, brave\nFeatures: Dialogue\nSummary: A shy rabbit finds the courage to save a friend in the garden.\nStory:",
}
THETA = {"base": 10_000, "long": 100_000, "instruct": 100_000}


@torch.no_grad()
def sample(model, tok, prompt, n=256, seed=0, temperature=0.8, top_k=40):
    model.eval()
    eot = tok.token_to_id(EOT)
    idx = torch.tensor([tok.encode(prompt).ids], device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(idx, n, temperature=temperature, top_k=top_k, eot=None, gen=gen)
    new = out[0, idx.size(1):].tolist()
    parts, cur = [], []
    for t in new:
        if t == eot:
            parts.append(tok.decode(cur)); cur = []
        else:
            cur.append(t)
    parts.append(tok.decode(cur))
    return {"prompt": prompt, "text": f"\n{EOT}\n".join(parts), "tokens": len(new), "docs": len(parts)}


def main():
    tok = load_tokenizer(os.path.join(DATA, "tokenizer.json"))
    m = json.load(open(os.path.join(DATA, "meta.json")))
    val_texts = stream_stories("validation", 4000)
    inst_texts = stream_instruct(2000)
    comp = {"stories": compression_ratio(tok, val_texts), "instruct": compression_ratio(tok, inst_texts)}
    comp = {k: {"bytes_per_token": v[0], "bytes": v[1], "tokens": v[2]} for k, v in comp.items()}
    # kayıp EOT tahminlerini de içerir -> token sayısı EOT dahil (meta), bayt aynı 4.000 hikâyeden
    bpt = comp["stories"]["bytes"] / m["stories_val"]
    cfg = json.load(open(os.path.join(MAIN_RUNS, "train_log.json")))["config"]
    x, y, _ = fixed_batch(batcher("stories_val"), 64, 256, seed=7)
    models, samples = {}, {}
    for ph in ("base", "long", "instruct"):
        model = HsynAI(ModelConfig(**cfg)).cuda()
        model.load_state_dict(torch.load(os.path.join(MAIN_RUNS, ph, "model.pt"))["state"])
        model.set_rope_theta(THETA[ph])
        loss = loss_on(model, x, y)
        models[ph] = {"stories_loss": loss, "bpb": loss / (bpt * math.log(2)), "ppl": math.exp(loss)}
        samples[ph] = [sample(model, tok, PROMPTS[ph], seed=s) for s in (0, 1)]
        print(ph, models[ph], flush=True)
    save("measurement", {"compression": comp, "models": models, "samples": samples,
                         "vocab": m["vocab"], "note": "bpb = kayıp / (bayt/token * ln2); EOT tahmini kayba dahil"})


if __name__ == "__main__":
    main()
