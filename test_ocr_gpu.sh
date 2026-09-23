#!/bin/bash
# GPU smoke test: does the paddle-3.2.2 sidecar train SVTR_LCNet on GPU (1 epoch)?
set -e
PY=/opt/venv-paddle/bin/python
echo "== GPU count =="
$PY -c "import paddle; print('cuda:', paddle.is_compiled_with_cuda(), '| gpus:', paddle.device.cuda.device_count())"
echo "== build GPU 1-epoch config =="
$PY - <<'PY'
import yaml
c=yaml.safe_load(open('/app/data/models/ocr/44_test_OCR/rec/config.yml'))
ds='/app/data/datasets/44_test_OCR/ocr'
c['Global'].update(use_gpu=True, epoch_num=1, save_model_dir='/tmp/out',
                   character_dict_path=ds+'/dict.txt', print_batch_step=1,
                   eval_batch_step=[0,999999])
c['Global'].pop('pretrained_model', None)
for s,f in (('Train','rec_train.txt'),('Eval','rec_val.txt')):
    c[s]['dataset']['data_dir']=ds
    c[s]['dataset']['label_file_list']=[ds+'/'+f]
    c[s]['loader']['num_workers']=0
    c[s]['loader']['batch_size_per_card']=2
yaml.safe_dump(c, open('/tmp/g.yml','w')); print('config ready')
PY
echo "== train on GPU =="
cd /app/third_party/PaddleOCR
$PY tools/train.py -c /tmp/g.yml 2>&1 | grep -iE "device Place|global_step: (1|5|10|20),|Error|no kernel|save model|Exception" | head -15
echo "== EXIT $? =="
