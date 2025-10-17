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
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/testdata/emoref emoref/ --recursive
fi


# get spk2id
if [ ${start_stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
	mkdir filelists
	cat /speechfs01/users/xuanwu/tts/work2024/startts/s2/filelists/train.list /speechfs01/users/xuanwu/tts/work2024/startts/s3_up80k/filelists/train.list /speechfs03/users/xuanwu/tts/data/ximalaya/liu_tts_2403/select/train.list /speechfs03/users/xuanwu/tts/data/emilia/emilia_en_20241124.clean.csv /speechfs02/users/siyi/data/others/game.list > filelists/train.list
	cat /speechfs01/users/xuanwu/tts/work2024/startts/s2/filelists/val.list > filelists/val.list
fi

# 微调gpt
if [ ${start_stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
        echo "current_dir: $current_dir/../../../../startts"
        echo "export PYTHONPATH=$current_dir/../../../../startts:\${PYTHONPATH}"
        export PYTHONPATH=$current_dir/../../../../startts:${PYTHONPATH}
	accelerate launch  --num_processes 8 --main_process_port=9998 train_speed.py -c config_gpt.yaml -m exp/gpt_speed
fi

# gpt 微调后推理结果
if [ ${start_stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
        echo "current_dir: $current_dir/../../../../startts"
        echo "export PYTHONPATH=$current_dir/../../../../startts:\${PYTHONPATH}"
        export PYTHONPATH=$current_dir/../../../../startts:${PYTHONPATH}
	exit 0
	rm -rf output/gpt_speed_woc
	mkdir -p output/gpt_speed_woc
	python infer_speed_woc.py

	rm -rf output/gpt_speed
	mkdir -p output/gpt_speed
	python infer_speed.py
fi

exit 0

# 微调bigvgan
if [ ${start_stage} -le 6 ] && [ ${stop_stage} -ge 6 ]; then
        echo "current_dir: $current_dir/../../../../startts"
        echo "export PYTHONPATH=$current_dir/../../../../startts:\${PYTHONPATH}"
        export PYTHONPATH=$current_dir/../../../../startts:${PYTHONPATH}
	CUDA_VISIBLE_DEVICES=1,2,3 python train_scode_bigvgan.py
fi

# bigvgan 微调后推理结果
if [ ${start_stage} -le 7 ] && [ ${stop_stage} -ge 7 ]; then
        echo "current_dir: $current_dir/../../../../startts"
        echo "export PYTHONPATH=$current_dir/../../../../startts:\${PYTHONPATH}"
        export PYTHONPATH=$current_dir/../../../../startts:${PYTHONPATH}
        rm -rf output/scode_bigvgan
        mkdir -p output/scode_bigvgan
        python infer_scode_bigvgan.py
fi

# 模型备份
if [ ${start_stage} -le 8 ] && [ ${stop_stage} -ge 8 ]; then
        rm -rf exp/output
	rm -rf exp/filelists
	cp -r output exp/
	cp -r filelists exp/
	aws --endpoint-url=http://jssz-boss.bilibili.co s3 cp exp s3://cv_platform/audioai/tts/xttsftbased202502/exp/$speak_name --recursive
fi

# tts推理，下载必要模型
if [ ${start_stage} -le 9 ] && [ ${stop_stage} -ge 9 ]; then
	rm -rf tts
	git clone -b xtts-bigvgan --depth=1 https://oauth2:glpat-2HC7cTwdhrugJNqs4xg4@git.bilibili.co/speech/tts
	cd tts
	bash scripts/download_model.sh common
	git clone --depth 1 -b ja https://oauth2:glpat-D-3fvgMPhM8wB3Bggc7R@git.bilibili.co/speech/tts-lexicon checkpoints/tts-lexicon
	git clone --depth 1 https://oauth2:glpat-KuwftuJMhxZrtamse7Wp@git.bilibili.co/speech/textprocessing textprocessing
	aws --profile ai-tts-data --endpoint-url=http://jssz-inner-boss.bilibili.co s3 cp s3://ai-tts-data/tts/model/startts/online/202502/ checkpoints/xttsv2/  --recursive
	cd ..
fi

# tts推理
if [ ${start_stage} -le 10 ] && [ ${stop_stage} -ge 10 ]; then
	cp exp/gpt/epoch_200.pth tts/checkpoints/xttsv2/gpt.pth
	cp exp/bigvgan/g_00010000 tts/checkpoints/xttsv2/bigvgan_generator.pth

	cp zero.txt tts/test/data/zero.txt

	rm -rf tts/zero-shot-test
	mkdir -p tts/zero-shot-test
	cp test.wav tts/zero-shot-test

	cd tts
	python get_prompt_xtts.py

	rm -rf output_pitch
	mkdir output_pitch
	python xttsv2_infer.py
fi
