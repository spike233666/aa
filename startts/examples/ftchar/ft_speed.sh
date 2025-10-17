#!/bin/bash
set -e


speak_name=$1
start_stage=$2
stop_stage=$3

current_dir=$(pwd)

# 下载基础模型
if [ ${start_stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
	# aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/startts/online/xttsv2/20240808/ checkpoints/xttsv2/  --recursive
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/startts/online/202502/ 202502 --recursive
fi

# 微调gpt
if [ ${start_stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
        echo "current_dir: $current_dir/../../../../startts"
        echo "export PYTHONPATH=$current_dir/../../../../startts:\${PYTHONPATH}"
        export PYTHONPATH=$current_dir/../../../../startts:${PYTHONPATH}
	accelerate launch  --num_processes 4 --main_process_port=9998 train_gpt_speed.py -c config_base_gpt.yaml -m exp/gpt_speed
fi

# gpt 微调后推理结果
if [ ${start_stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
	cat filelists/val.list | head -n 1 | cut -d "|" -f 2 | awk '{print "cp "$0" test.wav"}' | bash
        echo "current_dir: $current_dir/../../../../startts"
        echo "export PYTHONPATH=$current_dir/../../../../startts:\${PYTHONPATH}"
        export PYTHONPATH=$current_dir/../../../../startts:${PYTHONPATH}
	# mkdir output_dub
	# python infer_dub.py
	# exit 0

	rm -rf output/gpt_speed
	mkdir -p output/gpt_speed
	python infer_speed.py
fi
