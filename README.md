# StarTTS

![img.png](img.png)

# 简介
StarTTS 基于tortoise 及 XTTS_v2 优化，大体思路是由AR生成梅尔token，
基于AR latent 通过diffusion模块重建语音。

# Tested Environments
- Python 3.10, PyTorch 2.1.2, CUDA 11.8

# Training
### 0. 镜像
```
hub.bilibili.co/jupyter/snapshot-zhousiyi02:fish-speech-1.0.5
```

### cd 项目

```
cd /workspace
git clone -b xdh https://git.bilibili.co/aispeech/startts
cd startts
pip install -r requirements.txt 
export PYTHONPATH=/workspace/startts:${PYTHONPATH}
```

### 1. VQVAE
- training\
accelerate launch --multi_gpu --num_processes 4 startts/vqvqe/train_ms.py -c config.yaml -m exp/baseline_lossl1_gpu4
- test\
startts/vqvae/inference.py --checkpoint exp/baseline_lossl1_gpu4/epoch_19.pth --config config.yaml --test_file wav.list --outdir test_out --gpu 2 --infer --rwav
### 2. GPT
- training\
accelerate launch --multi_gpu --num_processes 4 startts/gpt/train_ms.py -c config.yaml -m exp/baseline_gpt_gpu4
### 3. Diffusion
- training\
accelerate launch --multi_gpu --num_processes 4 startts/diffusion/train_ms.py -c config.yaml -m exp/baseline_diffusion_gpu4
### 4. Test
- pipeline\
python startts/bin/test.py
