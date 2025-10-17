#!/bin/bash
set -e

current_dir=$(pwd)
echo "current_dir: $current_dir/../../../../startts"
echo "export PYTHONPATH=$current_dir/../../../../startts:\${PYTHONPATH}"
export PYTHONPATH=$current_dir/../../../../startts:${PYTHONPATH}

# python train.py \
# --config configs/presets/config_dit_mel_seed_uvit_whisper_small_wavenet.yml \
# --dataset-dir ./mydata \
# --run-name output \
# --batch-size 4 \
# --max-steps 1000 \
# --max-epochs 1000 \
# --save-every 100 \
# --num-workers 2\

python train_gpt_new_v1_japan_debug.py \
    --config configs/presets/config_dit_mel_seed_uvit_whisper_small_wavenet.yml \
    --pretrained-ckpt /cubefs/users/haoen/speechfs02/users/haoen/startts/startts/egs2/seed-vc-fhe-0821/runs/output-gpt-new-v1/DiT_epoch_00004_step_87565.pth \
    --dataset-dir /tts/cmn_tts_20230101_20231120/select/flac_cut/bilibili/ \
    --run-name output-gpt-new-v1-japan \
    --batch-size 24 \
    --max-steps 1000000 \
    --max-epochs 1000 \
    --save-every 5000 \
    --num-workers 4 \
