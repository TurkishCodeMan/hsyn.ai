"""Veri: indirme, token dizilerine çevirme, talimat maskeleri ve batch örnekleme.

Disk düzeni (data/):
  tokenizer.json                 8.192'lik BPE
  stories_train.bin              TinyStories'in ilk 420k hikâyesi (ana boru hattı)
  stories_full_train.bin         TinyStories'in tamamı (~2,1M hikâye; token ölçekleme ablasyonu)
  stories_val.bin                doğrulama
  instruct_{train,val}.bin       TinyStoriesInstruct, tüm tokenlerde kayıp (ana boru hattı)
  sft_{train,val}.bin/.mask      aynı veri, "Story:" sonrası maskeli (mask=1: kayıp hesaplanır)
  meta.json                      token sayıları, bayt sayıları

Kullanım:  python -m hsyn.data --out data            (ana veri)
           python -m hsyn.data --out data --extra    (tam TinyStories + SFT maskeleri)
"""
import argparse
import json
import os

os.environ.setdefault("RAYON_NUM_THREADS", "4")        # tokenizer'ın tüm çekirdekleri kaplamasını önle

import numpy as np
import torch
from datasets import load_dataset

from .tokenizer import EOT, load_tokenizer, train_tokenizer

STORY_TAG = "Story:"


# ---------------------------------------------------------------- indirme
def stream_stories(split, n=None):
    out = []
    for row in load_dataset("roneneldan/TinyStories", split=split, streaming=True):
        t = (row.get("text") or "").strip()
        if t:
            out.append(t)
        if n and len(out) >= n:
            break
    return out


def stream_instruct(n):
    """TinyStoriesInstruct satır satır gelir; '<|endoftext|>' ile ayrılmış örnekleri birleştirir."""
    docs, buf = [], []
    for row in load_dataset("roneneldan/TinyStoriesInstruct", split="train", streaming=True):
        line = row["text"]
        if line.strip() == EOT:
            if buf:
                docs.append("\n".join(buf).strip())
                buf = []
            if len(docs) >= n:
                break
        else:
            buf.append(line)
    return docs


# ---------------------------------------------------------------- token dizileri
def encode_docs(tok, docs):
    eot = tok.token_to_id(EOT)
    ids = []
    for enc in tok.encode_batch(docs):
        ids.extend(enc.ids)
        ids.append(eot)
    return np.array(ids, dtype=np.uint16)


def encode_sft(tok, docs):
    """İstem ("Story:" dahil) mask=0, hikâye ve EOT mask=1. Story etiketi olmayan örnekler atlanır."""
    eot = tok.token_to_id(EOT)
    prompts, replies = [], []
    for d in docs:
        k = d.find(STORY_TAG)
        if k < 0:
            continue
        prompts.append(d[:k + len(STORY_TAG)])
        replies.append(d[k + len(STORY_TAG):])
    ids, mask = [], []
    for p, r in zip(tok.encode_batch(prompts), tok.encode_batch(replies)):
        ids.extend(p.ids); mask.extend([0] * len(p.ids))
        ids.extend(r.ids); mask.extend([1] * len(r.ids))
        ids.append(eot); mask.append(1)
    return np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.uint8)


def encode_to_file(tok, ds, path, chunk=20_000):
    """Büyük veri: parça parça kodlayıp dosyaya ekler (RAM'de tüm token listesi tutulmaz).
    ds: diske eşlenmiş HF Dataset. Dönüş: (token sayısı, bayt sayısı, belge sayısı)."""
    eot = tok.token_to_id(EOT)
    n_tok = n_bytes = n_docs = 0
    with open(path, "wb") as f:
        for i in range(0, len(ds), chunk):
            texts = [t.strip() for t in ds[i:i + chunk]["text"] if t and t.strip()]
            for enc in tok.encode_batch(texts):
                a = np.array(enc.ids + [eot], dtype=np.uint16)
                a.tofile(f)
                n_tok += a.size
            n_bytes += sum(len(t.encode("utf-8")) for t in texts)
            n_docs += len(texts)
            if (i // chunk) % 10 == 0:
                print(f"  {i + chunk:,}/{len(ds):,} belge, {n_tok:,} token", flush=True)
    return n_tok, n_bytes, n_docs


def load_bin(path):
    return np.memmap(path, dtype=np.uint16, mode="r")


def load_mask(path):
    return np.memmap(path, dtype=np.uint8, mode="r")


# ---------------------------------------------------------------- batch örnekleme
class Batcher:
    """Token dizisinden rastgele pencereler örnekler (epoch yok). İsteğe bağlı kayıp maskesi."""

    def __init__(self, arr, mask=None):
        self.arr, self.mask = arr, mask

    def sample(self, B, T, gen, device="cuda"):
        ix = torch.randint(len(self.arr) - T - 1, (B,), generator=gen).tolist()
        x = torch.stack([torch.from_numpy(self.arr[i:i + T].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.arr[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
        m = None
        if self.mask is not None:
            m = torch.stack([torch.from_numpy(self.mask[i + 1:i + 1 + T].astype(np.float32)) for i in ix]).to(device)
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True), m


class MixedBatcher:
    """Birden fazla kaynağı oranlarıyla karıştırır (midtraining, replay). Maske yoksa 1 kabul edilir."""

    def __init__(self, parts):
        self.parts = parts                                  # [(Batcher, ağırlık), ...]
        w = torch.tensor([p[1] for p in parts], dtype=torch.float)
        self.w = w / w.sum()

    def sample(self, B, T, gen, device="cuda"):
        src = torch.multinomial(self.w, B, replacement=True, generator=gen)
        xs, ys, ms = [], [], []
        for k, (b, _) in enumerate(self.parts):
            n = int((src == k).sum())
            if n == 0:
                continue
            x, y, m = b.sample(n, T, gen, device)
            xs.append(x); ys.append(y)
            ms.append(m if m is not None else torch.ones_like(y, dtype=torch.float))
        return torch.cat(xs), torch.cat(ys), torch.cat(ms)


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--stories", type=int, default=420_000)
    ap.add_argument("--instruct", type=int, default=90_000)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--extra", action="store_true", help="tam TinyStories ve SFT maskelerini üret")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.out, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    tok_path = os.path.join(a.out, "tokenizer.json")

    def save(name, arr, texts=None):
        arr.tofile(os.path.join(a.out, name + ".bin"))
        meta[name] = int(arr.size)
        if texts is not None:
            meta[name + "_bytes"] = int(sum(len(t.encode("utf-8")) for t in texts))
        print(f"{name}: {arr.size:,} token", flush=True)

    if not a.extra:
        stories = stream_stories("train", a.stories)
        val = stream_stories("validation", 4000)
        inst = stream_instruct(a.instruct + 2000)
        tok = train_tokenizer(stories[:120_000] + inst[:30_000], a.vocab)
        tok.save(tok_path)
        meta.update({"vocab": tok.get_vocab_size(), "eot": tok.token_to_id(EOT)})
        save("stories_train", encode_docs(tok, stories), stories)
        save("stories_val", encode_docs(tok, val), val)
        save("instruct_train", encode_docs(tok, inst[:-2000]), inst[:-2000])
        save("instruct_val", encode_docs(tok, inst[-2000:]), inst[-2000:])
    else:
        tok = load_tokenizer(tok_path)
        val = stream_stories("validation", 4000)
        meta["stories_val_bytes"] = int(sum(len(t.encode("utf-8")) for t in val))
        print("Tam TinyStories kodlanıyor (parça parça)...", flush=True)
        ds = load_dataset("roneneldan/TinyStories", split="train")       # diske eşlenmiş arrow
        n_tok, n_bytes, n_docs = encode_to_file(tok, ds, os.path.join(a.out, "stories_full_train.bin"))
        meta.update({"stories_full_train": n_tok, "stories_full_train_bytes": n_bytes, "stories_full_docs": n_docs})
        json.dump(meta, open(meta_path, "w"), indent=2)
        print("SFT maskeleri hazırlanıyor...", flush=True)
        inst = stream_instruct(a.instruct + 2000)
        for name, docs in (("sft_train", inst[:-2000]), ("sft_val", inst[-2000:])):
            ids, mask = encode_sft(tok, docs)
            ids.tofile(os.path.join(a.out, name + ".bin")); mask.tofile(os.path.join(a.out, name + ".mask"))
            meta[name] = int(ids.size); meta[name + "_masked_frac"] = float(mask.mean())
            print(f"{name}: {ids.size:,} token, kayıp hesaplanan pay {mask.mean():.1%}", flush=True)
    json.dump(meta, open(meta_path, "w"), indent=2)


if __name__ == "__main__":
    main()
