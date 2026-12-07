"""Eğitim döngüsü: WSD zamanlaması, AdamW, gradyan kırpma, snapshot'lar, ıraksama tespiti."""
import math
import os
import time

import torch

from .config import OPT


def lr_at(step, p, final_frac=OPT["final_lr_frac"]):
    """Warmup -> sabit -> doğrusal düşüş (WSD). Son değer tepe LR x final_frac."""
    S, w, d0 = p.steps, p.warmup, int(p.steps * (1 - p.decay))
    if step < w:
        return p.lr * (step + 1) / w
    if step < d0:
        return p.lr
    return p.lr * (1 - (1 - final_frac) * (step - d0) / max(1, S - d0))


def make_optimizer(raw, lr, opt=OPT):
    decay, no_decay = [], []
    for prm in raw.parameters():
        (decay if prm.dim() >= 2 else no_decay).append(prm)   # norm ağırlıkları decay dışı
    return torch.optim.AdamW([{"params": decay, "weight_decay": opt["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=opt["betas"], fused=True)


def snapshot_steps(p):
    return sorted(set(int(round(i * p.steps / p.snaps)) for i in range(p.snaps + 1)))


def train_phase(model, raw, p, batcher, eval_fn=None, out_dir=None, save_snaps=False, seed=None,
                device="cuda", opt=OPT, log_every=10, print_every=200, diverge_at=None):
    """Bir fazı eğitir.

    model: (derlenmiş olabilir) ileri geçiş, raw: parametreler için asıl modül.
    eval_fn(model) -> float: snapshot adımlarında doğrulama kaybı.
    save_snaps: out_dir/snap_XXX.pt dosyalarına düzleştirilmiş ağırlıkları yazar (loss landscape için).
    diverge_at: kayıp NaN olur ya da warmup sonrası 20 adımlık ortalama bu değeri aşarsa eğitim durur.
    """
    raw.set_rope_theta(p.theta)
    o = make_optimizer(raw, p.lr, opt)
    gen = torch.Generator().manual_seed(seed if seed is not None else 1000)
    snaps = set(snapshot_steps(p))
    rec = {"phase": p.to_dict(), "train": [], "snapshots": [], "diverged": False}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    t0, tok, k, recent = time.time(), 0, 0, []
    model.train()
    for step in range(p.steps + 1):
        if step in snaps:
            vl = eval_fn(model) if eval_fn else float("nan")
            rec["snapshots"].append({"step": step, "val_loss": vl, "tokens": tok})
            if save_snaps and out_dir:
                torch.save({"step": step, "vec": raw.flat_params().float().cpu()}, os.path.join(out_dir, f"snap_{k:03d}.pt"))
            k += 1
        if step == p.steps:
            break
        lr = lr_at(step, p, opt["final_lr_frac"])
        for g in o.param_groups:
            g["lr"] = lr
        x, y, m = batcher.sample(p.batch, p.seq, gen, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y, mask=m, z_loss=p.z_loss)
        o.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(raw.parameters(), opt["grad_clip"])
        o.step()
        tok += x.numel()
        lv = loss.item() if (step % log_every == 0 or diverge_at) else None
        if step % log_every == 0:
            rec["train"].append([step, round(lv, 4), lr, round(float(gn), 4)])
        if diverge_at:
            recent = (recent + [lv])[-20:]
        # ıraksama: NaN/inf ya da warmup sonrası son 20 adımın ortalaması eşiğin üstünde (tek sıçrama sayılmaz)
        if diverge_at and (not math.isfinite(lv) or (step >= p.warmup and len(recent) == 20
                                                      and sum(recent) / 20 > diverge_at)):
            rec["diverged"], rec["diverged_step"] = True, step
            print(f"[{p.name}] ıraksadı: adım {step}, kayıp {lv}", flush=True)
            break
        if print_every and step % print_every == 0:
            print(f"[{p.name}] adım {step:5d}  kayıp {lv if lv is not None else loss.item():.4f}  "
                  f"{tok / max(time.time() - t0, 1e-9):,.0f} tok/sn", flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["tokens"] = tok
    return rec
