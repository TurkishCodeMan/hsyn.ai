"""hsyn.ai: küçük bir dil modelini sıfırdan eğitmek ve eğitimin kayıp yüzeyini görselleştirmek.

Modüller:
  config      model ve eğitim ayarları (tek doğruluk kaynağı)
  tokenizer   byte-level BPE eğitimi, sıkıştırma oranı
  data        veri indirme, token dizileri, talimat maskeleri, batch örnekleme
  model       HsynAI decoder (ablasyon anahtarlarıyla)
  train       WSD zamanlaması, eğitim döngüsü, snapshot'lar
  landscape   PCA düzlemi ve kayıp ızgarası
  evaluate    doğrulama kaybı, bits-per-byte, pozisyona göre kayıp, metin üretimi
"""
