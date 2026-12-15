#!/bin/bash
# JAEHONG Major 7: 외부 18개국 LOCO 재실행(원고 표 VII과 같은 설정) + 테스트 점 예측 저장. GPU 0만.
cd "$(dirname "$0")"; export CUDA_VISIBLE_DEVICES=0 EXT_DR_LAG=1 EXT_DUMP_PREDS=1 PYTHONUNBUFFERED=1
python -u -c "
import external_pa as E
specs=[('peakaware_nocross',True,'A_mse'),('peakaware_nocross',False,'A_mse'),
       ('lstm',True,'A_mse'),('lstm',False,'A_mse'),('dlinear',True,'A_mse'),('dlinear',False,'A_mse')]
E.main((0,1,2), specs=specs, tag='_p1b_1103')
"
