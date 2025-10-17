#!/bin/bash41
set -e


#speak_name=$1
start_stage=$1
stop_stage=$2

current_dir=$(pwd)

# 下载基础模型
if [ ${start_stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
	# aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/startts/online/xttsv2/20240808/ checkpoints/xttsv2/  --recursive
	# aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/startts/online/202502/ 202502 --recursive
	# aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/testdata/emoref emoref/ --recursive
	aws --profile vanka0051 --endpoint-url=http://shylf-inner-boss.bilibili.co s3 cp s3://vanka0051/xiandanhuang/202502 202502 --recursive
	aws --profile vanka0051 --endpoint-url=http://shylf-inner-boss.bilibili.co s3 cp s3://vanka0051/xiandanhuang/filelist_japan filelists --recursive
fi

# 微调gpt
if [ ${start_stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
        echo "current_dir: $current_dir/../../../../startts"
        echo "export PYTHONPATH=$current_dir/../../../../startts:\${PYTHONPATH}"
        export PYTHONPATH=$current_dir/../../../../startts:${PYTHONPATH}
	# export CUDA_VISIBLE_DEVICES=0,1	
	accelerate launch --num_processes 2 --main_process_port=9998 train_scode_gpt.py -c config_scode_gpt.yaml -m exp_v1/
	# accelerate launch --cpu startts/egs2/japan/train_scode_gpt.py -c startts/egs2/japan/config_scode_gpt.yaml -m startts/egs2/japan/exp_v1/
fi

# gpt 微调后推理结果
if [ ${start_stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
        echo "current_dir: $current_dir/../../../../startts"
        echo "export PYTHONPATH=$current_dir/../../../../startts:\${PYTHONPATH}"
	export PYTHONPATH=$current_dir/../../../../startts:${PYTHONPATH}
	# rm -rf output/gpt_scode
	# mkdir -p output/gpt_scode
	python infer_v1.py
fi
