"""Değerlendirme: doğrulama kaybı, bits-per-byte, pozisyona göre kayıp, metin üretimi."""
import math

import torch


def fixed_batch(batcher, n, T, seed, device="cuda"):
    return batcher.sample(n, T, torch.Generator().manual_seed(seed), device)


@torch.no_grad()
def loss_on(model, x, y, m=None, chunk=16):
    """Sabit bir batch üzerinde ortalama kayıp (bellek için parçalı)."""
    model.eval()
    tot, cnt = 0.0, 0.0
    for i in range(0, x.size(0), chunk):
        xs, ys = x[i:i + chunk], y[i:i + chunk]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ce = model(xs, ys, reduction="none")
        if m is not None:
            ms = m[i:i + chunk]
            tot += float((ce * ms).sum()); cnt += float(ms.sum())
        else:
            tot += float(ce.sum()); cnt += ce.numel()
    model.train()
    return tot / max(cnt, 1)


def make_eval_fn(batcher, n, T, seed=1234, device="cuda"):
    x, y, m = fixed_batch(batcher, n, T, seed, device)
    return lambda model: loss_on(model, x, y, m)


def bits_per_byte(loss_nats, n_tokens, n_bytes):
    """Tokenizer'dan bağımsız ölçü: toplam bilgi (bit) / bayt."""
    return loss_nats * n_tokens / (n_bytes * math.log(2))


@torch.no_grad()
def per_position_loss(model, batcher, T, n=32, seed=99, device="cuda"):
    """Bağlam içindeki her pozisyon için ortalama kayıp (uzun bağlam ablasyonu)."""
    x, y, _ = fixed_batch(batcher, n, T, seed, device)
    model.eval()
    acc = torch.zeros(T, device=device)
    for i in range(0, n, 8):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            acc += model(x[i:i + 8], y[i:i + 8], reduction="none").sum(0)
    model.train()
    return (acc / n).cpu().tolist()


@torch.no_grad()
def generate_text(model, tok, prompt, n=256, temperature=0.8, top_k=40, seed=0, device="cuda"):
    model.eval()
    eot = tok.token_to_id("<|endoftext|>")
    ids = tok.encode(prompt).ids if prompt else [eot]
    idx = torch.tensor([ids], device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(idx, n, temperature=temperature, top_k=top_k, eot=eot,
                             gen=torch.Generator(device=device).manual_seed(seed))
    model.train()
    new = out[0, len(ids):].tolist()
    if new and new[-1] == eot:
        new = new[:-1]
    return tok.decode(new), len(new)
