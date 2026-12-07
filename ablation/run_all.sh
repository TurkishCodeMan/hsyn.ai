#!/usr/bin/env bash
# Tüm ablasyonlar, paylaşımlı sunucuya saygılı: en fazla 2 paralel kuyruk,
# her süreç 4 çekirdek / 12 GB RAM ile sınırlı, düşük öncelik (nice 19).
# Kullanım: bash ablation/run_all.sh        sonra: python -m ablation.report
set -u
cd "$(dirname "$0")/.."
mkdir -p ablation/logs

limit() {
  if systemd-run --user --scope -q true 2>/dev/null; then
    systemd-run --user --scope -q -p MemoryMax=12G -p CPUQuota=400% nice -n 19 "$@"
  else
    nice -n 19 "$@"
  fi
}
free_gpu() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1; }

lane() {
  for exp in "$@"; do
    echo "[$(date +%T)] $exp başlıyor"
    CUDA_VISIBLE_DEVICES=$(free_gpu) limit python3 -m ablation."$exp" > ablation/logs/"$exp".log 2>&1 \
      && echo "[$(date +%T)] $exp bitti" || echo "[$(date +%T)] $exp HATA (ablation/logs/$exp.log)"
  done
}

lane lr_sweep stability batch_size token_scaling &
sleep 60
lane architecture measurement long_context width_lr instruct_forgetting &
wait
echo "Hepsi bitti."
