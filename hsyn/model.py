"""HsynAI: küçük, Llama tarzı decoder-only dil modeli.

Varsayılan: pre-norm RMSNorm, RoPE, SwiGLU, paylaşımlı embedding, bias yok.
Ablasyon anahtarları (ModelConfig):
  norm      "rms" | "none"          RMSNorm'u kaldırmak
  norm_pos  "pre" | "post"          post-norm: x = Norm(x + f(x))
  pos       "rope" | "nope"         pozisyon kodlamasız (NoPE)
  ffn_type  "swiglu" | "silu"       kapısız SiLU FFN (d_ff = 4d ile parametre eşlenir)
  qk_norm   bool                    Q ve K'yi softmax öncesi RMSNorm'la (stabilite)
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab: int = 8192
    dim: int = 384
    layers: int = 6
    heads: int = 6
    ffn: int = 1024
    max_seq: int = 1024
    rope_theta: float = 10_000.0
    norm: str = "rms"
    norm_pos: str = "pre"
    pos: str = "rope"
    ffn_type: str = "swiglu"
    qk_norm: bool = False

    def to_dict(self):
        return asdict(self)


Config = ModelConfig  # geriye dönük uyumluluk


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)


def make_norm(c, d):
    return RMSNorm(d) if c.norm == "rms" else nn.Identity()


def rope_cache(seq, hd, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(seq, device=device).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x: B H T D
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None, : x.size(2)], sin[None, None, : x.size(2)]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c, self.h, self.hd = c, c.heads, c.dim // c.heads
        self.n1, self.n2 = make_norm(c, c.dim), make_norm(c, c.dim)
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.o = nn.Linear(c.dim, c.dim, bias=False)
        if c.qk_norm:
            self.qn, self.kn = RMSNorm(self.hd), RMSNorm(self.hd)
        if c.ffn_type == "swiglu":
            self.gate = nn.Linear(c.dim, c.ffn, bias=False)
        self.up = nn.Linear(c.dim, c.ffn, bias=False)
        self.down = nn.Linear(c.ffn, c.dim, bias=False)

    def attn(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        if self.c.qk_norm:
            q, k = self.qn(q), self.kn(k)
        if self.c.pos == "rope":
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, C))

    def mlp(self, x):
        h = F.silu(self.gate(x)) * self.up(x) if self.c.ffn_type == "swiglu" else F.silu(self.up(x))
        return self.down(h)

    def forward(self, x, cos, sin):
        if self.c.norm_pos == "pre":
            x = x + self.attn(self.n1(x), cos, sin)
            return x + self.mlp(self.n2(x))
        x = self.n1(x + self.attn(x, cos, sin))        # post-norm (orijinal Transformer)
        return self.n2(x + self.mlp(x))


class HsynAI(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = make_norm(c, c.dim)
        self._rope = None
        self.apply(self._init)
        for b in self.blocks:  # artık yola yazan projeksiyonları derinliğe göre küçült (GPT-2)
            nn.init.normal_(b.o.weight, std=0.02 / math.sqrt(2 * c.layers))
            nn.init.normal_(b.down.weight, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def set_rope_theta(self, theta):
        self.c.rope_theta = theta
        self._rope = None

    def logits(self, idx):
        T = idx.size(1)
        if self._rope is None or self._rope[0].size(0) < T or self._rope[0].device != idx.device:
            self._rope = rope_cache(max(T, self.c.max_seq), self.c.dim // self.c.heads, self.c.rope_theta, idx.device)
        cos, sin = self._rope
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, cos, sin)
        return F.linear(self.norm(x), self.emb.weight)  # paylaşımlı çıkış katmanı

    def forward(self, idx, targets=None, mask=None, reduction="mean", z_loss=0.0):
        """targets yoksa logit döner. reduction='none' token başına kaybı (B, T) döner.
        z_loss > 0 ise z_loss * logsumexp(logits)^2 eklenir (PaLM)."""
        logits = self.logits(idx)
        if targets is None:
            return logits
        lf = logits.float()
        ce = F.cross_entropy(lf.view(-1, lf.size(-1)), targets.view(-1), reduction="none").view(targets.shape)
        if reduction == "none":
            return ce
        if z_loss:
            ce = ce + z_loss * torch.logsumexp(lf, dim=-1).pow(2)
        if mask is not None:
            return (ce * mask).sum() / mask.sum().clamp(min=1)
        return ce.mean()

    # ---- loss landscape yardımcıları
    def flat_params(self):
        return torch.nn.utils.parameters_to_vector(self.parameters()).detach()

    @torch.no_grad()
    def load_flat(self, vec):
        torch.nn.utils.vector_to_parameters(vec.to(next(self.parameters()).dtype), self.parameters())

    def n_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        return n - self.emb.weight.numel() if non_embedding else n

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=40, eot=None, gen=None):
        for _ in range(n):
            logits = self(idx[:, -self.c.max_seq:])[:, -1].float() / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=gen)
            idx = torch.cat([idx, nxt], 1)
            if eot is not None and nxt.item() == eot:
                break
        return idx
