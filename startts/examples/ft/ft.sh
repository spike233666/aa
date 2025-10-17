#!/bin/bash
set -e


speak_name=$1
start_stage=$2
stop_stage=$3

# 下载基础模型
if [ ${start_stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/startts/online/xttsv2/20240808/ checkpoints/xttsv2/  --recursive
fi

# 下载训练数据
if [ ${start_stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
	echo "aws --endpoint-url=http://jssz-boss.bilibili.co s3 cp s3://cv_platform/audioai/tts/SPKS-24000/$speak_name/ data/$speak_name --recursive"
	aws --endpoint-url=http://jssz-boss.bilibili.co s3 cp s3://cv_platform/audioai/tts/SPKS-24000/$speak_name/ data/$speak_name --recursive
fi

# 生成meta
if [ ${start_stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
	python get_filelist.py
fi

# 生成filelist
if [ ${start_stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
	mkdir filelists
	cat data/train.meta > filelists/train.list
	cat data/train.meta | shuf -n 10 > filelists/val.list
fi

# 微调gpt
if [ ${start_stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
	export PYTHONPATH=/workspace/startts:${PYTHONPATH}
	accelerate launch  --num_processes 1 --main_process_port=9999 train_ft_gpt.py -c config_ft_gpt.yaml -m exp/gpt
fi

# 微调bigvgan
if [ ${start_stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
	export PYTHONPATH=/workspace/startts:${PYTHONPATH}
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/BigVGAN/0808/g_00145000 basemodel/gen.pt
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/BigVGAN/0808/do_00145000 basemodel/dis.pt
	python train_ft_bigvgan.py
fi
