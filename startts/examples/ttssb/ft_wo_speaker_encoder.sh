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
	echo "aws --endpoint-url=http://jssz-boss.bilibili.co s3 cp s3://cv_platform/audioai/tts/SPKS-24000/$speak_name/ data/$speak_name --recursive"
	aws --endpoint-url=http://jssz-boss.bilibili.co s3 cp s3://cv_platform/audioai/tts/SPKS-24000/$speak_name/ data/$speak_name --recursive
fi

# 生成meta
if [ ${start_stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
	export PYTHONPATH=/workspace/startts:${PYTHONPATH}
	cp data/yiqing/speak/ZH/text.2.0.txt data/yiqing/speak/ZH/text.txt
	cp data/RinaSSB/speak/ZH/text.3.0.txt data/RinaSSB/speak/ZH/text.txt
	python get_filelist.py > filelist.log
fi

# 生成filelist
if [ ${start_stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
	rm -rf filelists test_wavs
	mkdir filelists test_wavs
	# cat data/train.meta > filelists/train.list
	cat data/train.meta | shuf -n 10 > filelists/val.list
	cat data/train.meta filelists/val.list | sort | uniq -u  > filelists/train.list
	paste -d "|" <(cut -d "|" -f 3 filelists/val.list) | sort -u | awk '{print "grep \""$0"\" filelists/val.list | head -n 1"}' | bash | awk -F "|" '{print "cp "$2" test_wavs/"$3".wav"}' | bash
fi

# 生成embedding初始化参数
if [ ${start_stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
        export PYTHONPATH=/workspace/startts:${PYTHONPATH}
	rm -rf embeddings
	mkdir embeddings
	python get_speaker_embedding.py
fi

# 微调gpt
if [ ${start_stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
	export PYTHONPATH=/workspace/startts:${PYTHONPATH}
	accelerate launch  --num_processes 1 --main_process_port=9997 train_ft_gpt_wo_speaker_encoder.py -c config_ft_gpt_wsm.yaml -m exp/gpt_wo_speaker_encoder
fi

# 微调bigvgan
if [ ${start_stage} -le 6 ] && [ ${stop_stage} -ge 6 ]; then
	export PYTHONPATH=/workspace/startts:${PYTHONPATH}
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/BigVGAN/0808/g_00145000 basemodel/gen.pt
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/BigVGAN/0808/do_00145000 basemodel/dis.pt
	python train_ft_bigvgan.py
fi
