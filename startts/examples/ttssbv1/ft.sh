#!/bin/bash
set -e


speak_name=$1
start_stage=$2
stop_stage=$3

# 下载基础模型
if [ ${start_stage} -le 0 ] && [ ${stop_stage} -ge 0 ]; then
	# aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/startts/online/xttsv2/20240808/ checkpoints/xttsv2/  --recursive
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/startts/online/202410/ 202410 --recursive
fi

# 下载训练数据
if [ ${start_stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
	mkdir data
	# cp /speechfs01/users/siyi/chatTTS/wav_clean/1113/train.meta data/train.meta
	cp /speechfs01/users/siyi/chatTTS/process/train.meta data/train.meta
fi

# 生成filelist
if [ ${start_stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
	rm -rf filelists
	mkdir filelists
	# cat data/train.meta > filelists/train.list
	cat data/train.meta | shuf -n 20 > filelists/val.list
	cat data/train.meta filelists/val.list | sort | uniq -u  > filelists/train.list
fi

# 微调gpt
if [ ${start_stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
	export PYTHONPATH=/workspace/startts:${PYTHONPATH}
	accelerate launch  --num_processes 1 --main_process_port=9998 train_ft_gpt_text_loss0.py -c config_ft_gpt.yaml -m exp/gpt
fi

# gpt 微调后推理结果
if [ ${start_stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
        export PYTHONPATH=/workspace/startts:${PYTHONPATH}
        cat filelists/val.list | head -n 1 | cut -d "|" -f 2 | awk '{print "cp "$0" test.wav"}' | bash
        rm -rf output/gpt
        mkdir -p output/gpt
        python infer.py
fi
exit 0

# 微调bigvgan
if [ ${start_stage} -le 6 ] && [ ${stop_stage} -ge 6 ]; then
	export PYTHONPATH=/workspace/startts:${PYTHONPATH}
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/BigVGAN/0808/g_00145000 basemodel/gen.pt
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/BigVGAN/0808/do_00145000 basemodel/dis.pt
	python train_ft_bigvgan.py
fi
