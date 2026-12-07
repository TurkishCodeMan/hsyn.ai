#!/usr/bin/env bash
# hsyn.ai ana boru hattı: veri -> eğitim -> loss landscape -> Blender render -> web.
# Kullanım: ./run_all.sh            (en boş GPU'yu seçer; CPU iş parçacıkları sınırlı, düşük öncelik)
# Ablasyonlar ayrı:  bash ablation/run_all.sh && python -m ablation.report
set -euo pipefail
cd "$(dirname "$0")"
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-4} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
fi
echo "GPU: $CUDA_VISIBLE_DEVICES"
run() { nice -n 19 python3 "$@"; }
[ -f data/meta.json ] || run -m hsyn.data --out data                     # tokenizer + ana veri
[ -f data/sft_train.mask ] || run -m hsyn.data --out data --extra        # tam TinyStories + SFT maskeleri
run -m scripts.train_main                                                # base -> long -> instruct
run -m scripts.build_landscape --grid 41                                 # web/data/landscapes.{json,js}
if [ ! -x .venv-blender/bin/python ]; then
  uv venv -q --python 3.11 .venv-blender && uv pip install -q --python .venv-blender/bin/python "bpy==4.2.0" numpy
fi
mkdir -p web/renders
for f in base long instruct; do
  .venv-blender/bin/python blender/render_landscape.py --phase "$f" --out "web/renders/$f.png"
done
cp web/renders/base.png web/render.png
echo "Hazır:  cd web && python3 -m http.server 8765  ->  http://127.0.0.1:8765"
