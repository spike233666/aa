import torchaudio
import os
import re
import torch
import torch.nn.functional as F

import json
import numpy as np
from omegaconf import OmegaConf
from model_wo_speaker_encoder import UnifiedVoice
from startts.vqvae.xtts_dvae import DiscreteVAE
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.checkpoint import load_checkpoint
from startts.BigVGAN.models import BigVGAN as Generator

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
# from pypinyin import lazy_pinyin, Style
from dataset import tag2id 

model_dir = '202410'
config = '202410/config.yaml'
device = 'cuda:0'

cfg = OmegaConf.load(config)

## load vqvae model ##
dvae = DiscreteVAE(**cfg.vqvae)
dvae_path = os.path.join(model_dir, cfg.dvae_checkpoint)
load_checkpoint(dvae, dvae_path)
dvae = dvae.to(device)
dvae.eval()
print(">> vqvae weights restored from:", dvae_path)

## load gpt model ##
cfg_ = OmegaConf.load('config_ft_gpt.yaml')
gpt = UnifiedVoice(**cfg_.gpt)
gpt_path = 'exp/gpt_wo_speaker_encoder/epoch_200.pth' # os.path.join(model_dir, cfg.gpt_checkpoint)
load_checkpoint(gpt, gpt_path)
gpt = gpt.to(device)
gpt.eval()
print(">> GPT weights restored from:", gpt_path)
gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)
print('speaker_embeddings: ')
print(gpt.embedding)

## load vocoder ##
bigvgan = Generator(cfg.bigvgan)
bigvgan_path = os.path.join(model_dir, cfg.bigvgan_checkpoint) 
vocoder_dict = torch.load(bigvgan_path, map_location='cpu')
bigvgan.load_state_dict(vocoder_dict['generator'])
bigvgan = bigvgan.to(device)
bigvgan.eval()
print(">> bigvgan weights restored from:", bigvgan_path)


# cond_audio = '/speechfs01/data/tts/opensource/baker_BZNSYP/Wave/002650.wav'
cond_audio = '/workspace/startts/startts/examples/ttssb/data/RinaSSB/speak/ZH/wav/Rina_talk_ZH_20230207_000001.wav'


audio, sr = torchaudio.load(cond_audio)
if audio.shape[0] > 1:
    audio = audio[0].unsqueeze(0)
audio = torchaudio.transforms.Resample(sr, 24000)(audio)
cond_mel = MelSpectrogramFeatures()(audio).to(device)
print(f"cond_mel shape: {cond_mel.shape}")

auto_conditioning = cond_mel


with open('spk2id') as f:
    lines = f.readlines()
    spk2id = {}
    for line in lines:
        name, id_ = line.strip().split()
        spk2id[name] = int(id_)


top_p = .8
top_k = 30
temperature = 0.8
autoregressive_batch_size = 1
length_penalty = 0.0
num_beams = 3
repetition_penalty = 10.0
max_mel_tokens = 600
sampling_rate = 24000
lang = "EN"
lang = "ZH"
with open('filelists/val.list') as f:
    lines = f.readlines()
for sent in lines:
    wavs = []
    cs = sent.strip().split('|')
    speaker = spk2id[cs[2]]
    text_tokens = torch.IntTensor([int(e) for e in cs[6].split()]).unsqueeze(0).to(device)

    cs_ = cs[7].split()
    res = []
    tmp = [cs_[0]]
    flag = cs_[0]
    for i in range(1,len(cs_)):
        if (cs_[i] == 'SPACE') or (cs_[i] == flag):
            tmp.append(flag)
        else:
            flag = cs_[i]
            res.extend(tmp)
            tmp = [cs_[i]]
    res.extend(tmp)

    tag_tokens = torch.IntTensor([tag2id[e] for e in res]).unsqueeze(0).to(device)

    text_tokens = F.pad(text_tokens, (1, 0), value=0)
    text_tokens = F.pad(text_tokens, (0, 1), value=1)
    tag_tokens = F.pad(tag_tokens, (1, 0), value=gpt.start_tag_token)
    tag_tokens = F.pad(tag_tokens, (0, 1), value=gpt.stop_tag_token)

    print(text_tokens)
    print(text_tokens.shape)
    print(tag_tokens)
    print(tag_tokens.shape)
    with torch.no_grad():
        codes = gpt.inference_speech(auto_conditioning, text_tokens, tag_tokens,
                                    [speaker] * len(text_tokens),
                                    cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                    do_sample=True,
                                    top_p=top_p,
                                    top_k=top_k,
                                    temperature=temperature,
                                    num_return_sequences=autoregressive_batch_size,
                                    length_penalty=length_penalty,
                                    num_beams=num_beams,
                                    repetition_penalty=repetition_penalty,
                                    max_generate_length=max_mel_tokens)
        print(codes)
        print(codes.shape)
        codes = codes[:, :-2]

        latent = gpt(auto_conditioning, text_tokens,
                     torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                     torch.tensor([codes.shape[-1] * gpt.mel_length_compression], device=text_tokens.device),
                     tag_tokens,
                     [speaker]*len(text_tokens),
                     cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                     return_latent=True, clip_inputs=False)
        print(latent.shape)

        wav, _ = bigvgan(latent, auto_conditioning.transpose(1,2))
        wav = wav.squeeze(1).cpu()

        wav = 32767 * wav 
        torch.clip(wav, -32767.0, 32767.0)
        print(wav.shape)
        #wavs.append(wav[:, :-512])
        wavs.append(wav)

        wav = torch.cat(wavs, dim=1)
        torchaudio.save('output_wsm/{}.wav'.format(cs[0]), wav.type(torch.int16), 24000)
