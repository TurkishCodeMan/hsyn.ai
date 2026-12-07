# hsyn.ai

Sıfırdan eğitilen 13,8M parametreli küçük bir dil modeli, eğitiminin **kayıp yüzeyini (loss landscape)** gösteren etkileşimli 3D görselleştirici ve eğitim kararlarını tek tek sınayan **ablasyonlar**.

Fikir [Omoikane](https://goekdeniz-guelmez.github.io/Omoikane/) projesinden geliyor. Ablasyonların temeli [Stanford CS336](https://stanford-cs336.github.io/) dersleri ve Ödev 1. Model, eğitim, landscape hesabı, WebGL sahnesi ve Blender script'i sıfırdan yazıldı.

```bash
pip install -r requirements.txt
./run_all.sh                                   # veri + 3 faz eğitim + landscape + Blender render (1 GPU)
bash ablation/run_all.sh && python -m ablation.report   # tüm ablasyonlar (~1 saat, en fazla 2 paralel GPU)
cd web && python3 -m http.server 8765          # http://127.0.0.1:8765   ve   /ablation/
```

## Dizin yapısı

```
hsyn/                  kütüphane: her dosya tek bir iş
  tokenizer.py         byte-level BPE (8.192), sıkıştırma oranı
  data.py              indirme, token dizileri, SFT maskeleri, Batcher / MixedBatcher
  model.py             HsynAI: Llama tarzı decoder + ablasyon anahtarları (norm, norm_pos, pos, ffn_type, qk_norm)
  config.py            fazların ayarları (tek doğruluk kaynağı)
  train.py             WSD, AdamW, gradyan kırpma, z-loss, snapshot'lar, ıraksama tespiti
  evaluate.py          doğrulama kaybı, bits-per-byte, pozisyona göre kayıp, metin üretimi
  landscape.py         snapshot PCA düzlemi + kayıp ızgarası
scripts/
  train_main.py        ana boru hattı: base -> long -> instruct
  build_landscape.py   web/data/landscapes.{json,js}
ablation/              her deney ayrı ve okunabilir bir dosya
  common.py            kısa referans koşu (1.000 adım x 64 x 256 = 16,4M token)
  lr_sweep.py  token_scaling.py  batch_size.py  measurement.py  instruct_forgetting.py
  long_context.py  stability.py  width_lr.py  architecture.py
  report.py            results/*.json -> web/ablation/data/*.js
  results/             küçük JSON sonuçlar (repoda)
blender/render_landscape.py   aynı veriden Cycles render
web/                   bağımlılıksız site: index.html (model + yüzey), ablation/ (ablasyonlar)
```

## Model

Decoder-only, pre-norm Transformer: RMSNorm (eps 1e-6, float32), RoPE, SwiGLU (d_ff = 8/3·d = 1.024), paylaşımlı embedding, bias yok. d = 384, 6 katman, 6 baş × 64. Toplam 13.767.552 parametre, bunun 10,6M'i gömme dışı.

| Faz | Veri | Bağlam | Batch | Adım | Tepe LR | RoPE θ |
|---|---|---|---|---|---|---|
| `base` | TinyStories | 256 | 64 | 4.000 | 2e-3 | 10k |
| `long` | TinyStories | 1.024 | 16 | 600 | 4e-4 | 100k |
| `instruct` | TinyStoriesInstruct | 512 | 32 | 1.000 | 4e-4 | 100k |

AdamW (β 0,9 / 0,95, weight decay 0,1 yalnızca matrislerde), gradyan kırpma 1,0, WSD zamanlaması (son %25-30'da LR tepenin %10'una iner), bf16 + `torch.compile`.

## Ablasyonlar

Her deney kısa referans koşudan yalnızca tek bir şeyi değiştirir; veri sırası ve doğrulama pencereleri sabittir. Sonuçlar ve grafikler sitedeki `/ablation/` sayfasında, ham sayılar `ablation/results/` dizininde.

| # | Deney | Soru |
|---|---|---|
| 1 | `lr_sweep` | 2e-3 iyi bir seçim mi? Iraksama sınırı nerede? |
| 2 | `token_scaling` | 65M yerine 330M token (tam TinyStories) ne kazandırır? |
| 3 | `batch_size` | Aynı token bütçesinde batch 16–256; sabit ve karekök LR kuralları |
| 4 | `measurement` | Bayt/token, bits-per-byte, her fazdan 256 tokenlik örnekler |
| 5 | `instruct_forgetting` | Tüm token SFT, maskeli SFT, replay ve midtraining: hikâye ne kadar unutuluyor? |
| 6 | `long_context` | Pozisyona göre kayıp; TinyStories'te 1.024 bağlam gerçekten kullanılıyor mu? |
| 7 | `stability` | Yüksek LR'de QK-norm ve z-loss |
| 8 | `width_lr` | Genişlik büyüdükçe en iyi LR (DeepSeek tarzı uyum; muP yerine) |
| 9 | `architecture` | Norm yok, post-norm, NoPE, SiLU; her birinin kendi kayıp yüzeyiyle |

Paylaşımlı sunucuda çalışmak için `ablation/run_all.sh` aynı anda en fazla 2 deney koşturur. Her süreç `systemd-run` ile 4 çekirdek ve 12 GB RAM ile sınırlanır, `nice 19` önceliğiyle çalışır. Tam TinyStories tokenizasyonu da parça parça yapılır; RAM'de tüm token listesi tutulmaz.

## Kayıp yüzeyi nasıl hesaplanıyor

1. `D_i = W_i − W_0`: koşunun başlangıcına göre ağırlık hareketi.
2. T × T Gram matrisinin özvektörleriyle (CPU, float64) ağırlıkların en çok hareket ettiği iki birim yön, `d1` ve `d2`, bulunur.
3. Snapshot'lar düzleme izdüşürülür: `a_i = D_i·d1`, `b_i = D_i·d2`. Bu turuncu eğitim yolu.
4. 41 × 41 ızgaranın her noktasında `W_0 + a·d1 + b·d2` ağırlıklarıyla model gerçekten çalıştırılır ve sabit doğrulama pencerelerinde kayıp ölçülür.

Görselleştirici log10 kaybı Catmull-Rom ile 4 kat yumuşatır ve viridis renkleriyle kontur çizgileri çizer. Yön 2'nin derinliği okunabilirlik için sıkıştırılır, bu yüzden yüzey ölçekli değildir. `?faz=long` gibi bir URL doğrudan o fazı açar. `data/*.js` dosyaları sayesinde sayfa `file://` ile de çalışır.

## Lisans

MIT
