"""Ana boru hattının ayarları: tek doğruluk kaynağı. Web sayfası da bunları landscapes.json üzerinden okur."""
from dataclasses import asdict, dataclass, field


@dataclass
class PhaseConfig:
    name: str
    title: str
    data: str            # "stories" | "instruct" | "stories_full" | "sft" | "mix"
    seq: int
    batch: int
    steps: int
    lr: float
    warmup: int
    decay: float         # WSD: son kaç oranlık dilimde LR düşer
    snaps: int           # snapshot sayısı - 1 (başlangıç dahil eşit aralıklı)
    theta: float = 10_000.0
    z_loss: float = 0.0
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# tüm fazlar için ortak optimizasyon ayarları
OPT = dict(optimizer="AdamW", betas=(0.9, 0.95), weight_decay=0.1, grad_clip=1.0, final_lr_frac=0.1,
           schedule="WSD", precision="bf16 autocast + TF32", compile=True, seed=0)

PHASES = {
    "base": PhaseConfig("base", "Base: rastgele başlangıçtan ön eğitim", "stories",
                        seq=256, batch=64, steps=4000, lr=2e-3, warmup=100, decay=0.25, snaps=32, theta=10_000),
    "long": PhaseConfig("long", "Long: bağlamı 1.024 tokene uzatma", "stories",
                        seq=1024, batch=16, steps=600, lr=4e-4, warmup=30, decay=0.3, snaps=20, theta=100_000),
    "instruct": PhaseConfig("instruct", "Instruct: talimatlı ince ayar", "instruct",
                            seq=512, batch=32, steps=1000, lr=4e-4, warmup=30, decay=0.3, snaps=20, theta=100_000),
}
ORDER = ["base", "long", "instruct"]

# loss landscape ölçümünde kullanılan sabit doğrulama pencereleri: (pencere sayısı, uzunluk)
EVAL = {"base": (16, 256), "long": (4, 1024), "instruct": (8, 512)}
