#!/bin/bash
# Throwaway compat test: does PaddleOCR's classic tools/train.py run under paddle 3.x?
# Runs inside a container with the repo mounted at /app. CPU, 1 epoch, real dataset.
set -e
echo "==================== [1] apt libgomp1 ===================="
apt-get update -qq && apt-get install -y -qq libgomp1 >/dev/null 2>&1 && echo "libgomp1 ok"

echo "==================== [2] venv + paddle 3.x (cu129, cp312) ===================="
python3 -m venv /tmp/vp3
. /tmp/vp3/bin/activate
pip install -q --upgrade pip setuptools wheel
pip install -q paddlepaddle-gpu==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/
echo "==================== [3] PaddleOCR classic deps ===================="
pip install -q numpy==1.26.4 opencv-python-headless opencv-contrib-python-headless \
    shapely scikit-image pyclipper lmdb tqdm rapidfuzz cython pyyaml requests \
    albumentations albucore packaging

echo "==================== [4] import paddle ===================="
python -c "import paddle;print('paddle',paddle.__version__,'| cuda build:',paddle.is_compiled_with_cuda())"

echo "==================== [5] build CPU 1-epoch config from real dataset ===================="
python - <<'PY'
import yaml
src='/app/data/models/ocr/44_test_OCR/rec/config.yml'
c=yaml.safe_load(open(src))
ds='/app/data/datasets/44_test_OCR/ocr'
c['Global']['use_gpu']=False
c['Global']['epoch_num']=1
c['Global']['save_model_dir']='/tmp/out'
c['Global']['character_dict_path']=ds+'/dict.txt'
c['Global']['print_batch_step']=1
c['Global']['eval_batch_step']=[0,100000]
c['Global'].pop('pretrained_model',None)   # cold start — avoid Windows-path ckpt
for split,f in (('Train','rec_train.txt'),('Eval','rec_val.txt')):
    c[split]['dataset']['data_dir']=ds
    c[split]['dataset']['label_file_list']=[ds+'/'+f]
    c[split]['loader']['num_workers']=0
    c[split]['loader']['batch_size_per_card']=2
yaml.safe_dump(c,open('/tmp/test.yml','w'))
print('config ready ->/tmp/test.yml  (data_dir=%s)'%ds)
PY

echo "==================== [6] RUN tools/train.py (1 epoch, CPU) ===================="
cd /app/third_party/PaddleOCR
python tools/train.py -c /tmp/test.yml 2>&1 | tail -70
echo "==================== DONE (exit $?) ===================="
