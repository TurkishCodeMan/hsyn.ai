"""Loss landscape: snapshot'ların PCA düzlemi ve bu düzlemde ölçülen kayıp ızgarası.

  1. D_i = W_i - W_0                    fazın başlangıcına göre ağırlık hareketi
  2. G = D Dᵀ (T x T) özvektörleri      P x P kovaryans yerine Gram matrisi; d_k = Dᵀu_k / ‖·‖
  3. a_i = D_i·d1, b_i = D_i·d2          snapshot'ların düzleme izdüşümü (L2 birimi)
  4. W_0 + a d1 + b d2                   ızgaranın her noktasında sabit pencerelerde kayıp
"""
import glob
import os

import numpy as np
import torch

from .evaluate import loss_on


def load_snapshots(folder):
    files = sorted(glob.glob(os.path.join(folder, "snap_*.pt")))
    return [torch.load(f, map_location="cpu") for f in files]


def pca_plane(vecs):
    """CPU'da float64 (T x P matris GPU belleğine sığmayabilir)."""
    W0 = vecs[0].double()
    D = torch.stack([v.double() - W0 for v in vecs])
    lam, U = torch.linalg.eigh(D @ D.T)
    lam, U = lam.flip(0).clamp(min=0), U.flip(1)
    dirs = [(U[:, k] @ D) / (U[:, k] @ D).norm() for k in range(2)]
    share = (lam / lam.sum()).tolist()
    coords = torch.stack([D @ dirs[0], D @ dirs[1]], 1)
    for k in range(2):                       # yolun sonu pozitif tarafta kalsın
        if coords[-1, k] < 0:
            dirs[k], coords[:, k] = -dirs[k], -coords[:, k]
    return W0, dirs, coords.numpy(), share


def grid_axis(vals, n, margin=0.3):
    lo, hi = float(vals.min()), float(vals.max())
    span = max(hi - lo, 1e-6)
    return np.linspace(lo - margin * span, hi + margin * span, n)


@torch.no_grad()
def measure(model, snaps, x, y, m=None, grid=41, device="cuda", label=None):
    """snaps: [{"step", "vec"}]. Dönüş: görselleştiricinin beklediği sözlük (title/curve/stats hariç)."""
    vecs, steps = [s["vec"] for s in snaps], [s["step"] for s in snaps]
    W0, (d1, d2), coords, share = pca_plane(vecs)
    W0, d1, d2 = W0.float().to(device), d1.float().to(device), d2.float().to(device)

    def loss_at(vec):
        model.load_flat(vec)
        return loss_on(model, x, y, m)

    A, B = grid_axis(coords[:, 0], grid), grid_axis(coords[:, 1], grid)
    L = np.zeros((len(B), len(A)))
    for i, bv in enumerate(B):
        for j, av in enumerate(A):
            L[i, j] = loss_at(W0 + float(av) * d1 + float(bv) * d2)
        print(f"[{label or 'landscape'}] ızgara {i + 1}/{len(B)}", end="\r", flush=True)
    print()
    path = []
    for v, st, (ca, cb) in zip(vecs, steps, coords):
        own = loss_at(v.to(device))
        plane = loss_at(W0 + float(ca) * d1 + float(cb) * d2)
        path.append([round(float(ca), 4), round(float(cb), 4), st, round(own, 4), round(plane, 4)])
    L = np.nan_to_num(L, nan=float(np.nanmax(L[np.isfinite(L)])), posinf=float(np.nanmax(L[np.isfinite(L)])))
    return {
        "plane_share": round(share[0] + share[1], 4),
        "axis_share": [round(share[0], 4), round(share[1], 4)],
        "a": [round(float(v), 4) for v in A],
        "b": [round(float(v), 4) for v in B],
        "loss": [[round(float(v), 4) for v in row] for row in L],
        "path": path,
    }
