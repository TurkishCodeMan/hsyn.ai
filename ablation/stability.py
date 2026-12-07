"""7) Stabilite: yüksek LR'de QK-norm ve z-loss.

  QK-norm : Q ve K softmax'tan önce RMSNorm'lanır -> attention logitleri patlayamaz (OLMo 2, Gemma 2).
  z-loss  : 1e-4 * logsumexp(logits)^2 -> çıkış softmax normalizörü 0 civarında tutulur (PaLM).
Normal LR'de fark küçüktür; asıl soru "ıraksama sınırını ne kadar ileri iter?".
Kullanım:  python -m ablation.stability
"""
from .common import run, save, strip

LRS = [4e-3, 1.6e-2, 3.2e-2, 6.4e-2]
VARIANTS = {
    "baseline": ({}, {}),
    "qk_norm": ({"qk_norm": True}, {}),
    "z_loss": ({}, {"z_loss": 1e-4}),
    "qk_norm+z_loss": ({"qk_norm": True}, {"z_loss": 1e-4}),
}


def main():
    runs = []
    for lr in LRS:
        for name, (mo, po) in VARIANTS.items():
            r = strip(run(f"stab_{name}_{lr:g}", model_over=mo, phase_over={"lr": lr, **po}))
            r.update({"variant": name, "lr": lr})
            runs.append(r)
    save("stability", {"runs": runs, "lrs": LRS, "variants": list(VARIANTS)})


if __name__ == "__main__":
    main()
