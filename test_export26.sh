#!/bin/bash
# Can paddle 2.6.1 (CPU) export a checkpoint TRAINED by paddle 3.2.2? If yes → train on
# 3.2.2 (Blackwell GPU), export on a 2.6.1 CPU venv (classic export path works there).
set -e
apt-get update -qq && apt-get install -y -qq libgomp1 >/dev/null 2>&1
python3 -m venv /tmp/vp26
. /tmp/vp26/bin/activate
pip install -q --upgrade pip setuptools wheel
echo "== install paddle 2.6.1 (CPU) =="
pip install -q paddlepaddle==2.6.1 -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html
echo "== PaddleOCR deps + paddle2onnx =="
pip install -q numpy==1.26.4 opencv-python-headless opencv-contrib-python-headless \
    shapely scikit-image pyclipper lmdb tqdm rapidfuzz cython pyyaml requests \
    albumentations albucore packaging "paddle2onnx==1.3.1"
python -c "import paddle;print('paddle',paddle.__version__,'| cuda:',paddle.is_compiled_with_cuda())"
echo "== export the 3.2.2-trained DET checkpoint =="
cd /app/third_party/PaddleOCR
python tools/export_model.py \
    -c /app/data/models/ocr/49_TT-6018A_OCR_label/det/config.yml \
    -o Global.pretrained_model=/app/data/models/ocr/49_TT-6018A_OCR_label/det/best_accuracy \
       Global.save_inference_dir=/tmp/detexp_26 \
       Global.use_gpu=false 2>&1 | tail -18
echo "== inference model produced? =="
ls -la /tmp/detexp_26/ 2>/dev/null
echo "== paddle2onnx =="
MODEL=$( [ -f /tmp/detexp_26/inference.pdmodel ] && echo inference.pdmodel || echo inference.json )
paddle2onnx --model_dir /tmp/detexp_26 --model_filename "$MODEL" \
    --params_filename inference.pdiparams --save_file /tmp/det26.onnx \
    --opset_version 14 --enable_onnx_checker True 2>&1 | tail -6
ls -la /tmp/det26.onnx 2>/dev/null && echo "ONNX OK" || echo "ONNX FAILED"
echo "== EXIT $? =="
