import torchaudio
import os
import re
import torch
import torch.nn.functional as F
import sentencepiece as spm

import json
import numpy as np
from omegaconf import OmegaConf
from model_speed import UnifiedVoice
from startts.vqvae.xtts_dvae import DiscreteVAE
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.checkpoint import load_checkpoint
from startts.BigVGAN.models import BigVGAN as Generator

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.utils.utils import tokenize_by_CJK_char
# from pypinyin import lazy_pinyin, Style
from get_filelist import SponBehavior

model_dir = '202502'
config = '202502/config.yaml'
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
cfg_ = OmegaConf.load('config_base_gpt.yaml')
gpt = UnifiedVoice(**cfg_.gpt)
gpt_path = 'exp/gpt_speed/checkpoint_32000.pth' # os.path.join(model_dir, cfg.gpt_checkpoint)
load_checkpoint(gpt, gpt_path)
gpt = gpt.to(device)
gpt.eval()
print(">> GPT weights restored from:", gpt_path)
gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)

## load vocoder ##
bigvgan = Generator(cfg.bigvgan)
bigvgan_path = os.path.join(model_dir, cfg.bigvgan_checkpoint) 
vocoder_dict = torch.load(bigvgan_path, map_location='cpu')
bigvgan.load_state_dict(vocoder_dict['generator'])
bigvgan = bigvgan.to(device)
bigvgan.eval()
print(">> bigvgan weights restored from:", bigvgan_path)


use_spm = False
use_bbpe = False
use_bpe = False

if 'gpt_vocab' in cfg.dataset:
    tokenizer = VoiceBpeTokenizer(os.path.join(model_dir, cfg.dataset['gpt_vocab']))
else:
    tokenizer = spm.SentencePieceProcessor()
    tokenizer.load(os.path.join(model_dir, cfg.dataset['bpe_model']))
    use_bpe = True
    use_spm = True
    char_ratio = cfg.dataset['char_ratio'] if 'char_ratio' in cfg.dataset else 0.5
    pinyin_ratio_sen = cfg.dataset['pinyin_ratio_sen'] if 'pinyin_ratio_sen' in cfg.dataset else 0.2



cond_audio = 'test.wav'


# audio, sr = torchaudio.load(cond_audio)
# if audio.shape[0] > 1:
#     audio = audio[0].unsqueeze(0)
# audio = torchaudio.transforms.Resample(sr, 24000)(audio)
# cond_mel = MelSpectrogramFeatures()(audio).to(device)
# print(f"cond_mel shape: {cond_mel.shape}")
# auto_conditioning = cond_mel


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

text_process = SponBehavior()


# cases = ['1900225883_1429647491', '281384078_1347080726', '742333483_1165138828', '935329519_490046147', '207769868_402640302', '71293299_123528611', '921662545_1351157675']
cases = os.listdir('speed_scripts/demo.3.4.0')

for case in cases:
    if os.path.exists('output_dub/{}'.format(case)):
        print('{} done'.format(case))
        continue
    script = os.path.join('speed_scripts/demo.3.4.0/{}'.format(case), '{}.final.json'.format(case))
    base_dir = os.path.dirname(script)
    os.makedirs('output_dub/{}'.format(case), exist_ok=True)

    script = os.path.join('speed_scripts/tmp/', '{}.normalize.final.json'.format(case))
    
    with open(script, 'r') as f:
        data = json.load(f)
        
    for line in data:
        utt = str(line['id']).zfill(5)
        print('-------: ', utt)
        text = line['target_text']
        text = re.sub(r' +', ' ', text.strip())
        text = text_process.clean_pattern.sub(lambda x: text_process.rep_map[x.group()], text)
    
        star_time = line['start_time']
        end_time = line['end_time']
        num_token_tar = int((int(end_time) - int(star_time)) / 1000 * 24000 / 256 / 4)
        
        cond_audio = os.path.join(base_dir, 'prompt', utt+'.wav')

        cleand_text = tokenize_by_CJK_char(text)
        print(cleand_text)
        text_tokens = torch.IntTensor(tokenizer.encode(cleand_text)).unsqueeze(0).to(device)

        # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
        # text_tokens = F.pad(text_tokens, (1, 0), value=0)
        # text_tokens = F.pad(text_tokens, (0, 1), value=1)
        text_tokens = text_tokens.to(device)
        # print(text_tokens)
        # print(text_tokens.shape)
        
        
        audio, sr = torchaudio.load(cond_audio)
        if audio.shape[0] > 1:
            audio = audio[0].unsqueeze(0)
        audio = torchaudio.transforms.Resample(sr, 24000)(audio)
        cond_mel = MelSpectrogramFeatures()(audio).to(device)
        print(f"cond_mel shape: {cond_mel.shape}")
        auto_conditioning = cond_mel

        with torch.no_grad():
            wavs = []
            codes = gpt.inference_speech(auto_conditioning, text_tokens,
                                        cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                        num_codes = torch.tensor([num_token_tar], device=text_tokens.device),
                                        do_sample=True,
                                        top_p=top_p,
                                        top_k=top_k,
                                        temperature=temperature,
                                        num_return_sequences=autoregressive_batch_size,
                                        length_penalty=length_penalty,
                                        num_beams=num_beams,
                                        repetition_penalty=repetition_penalty,
                                        max_generate_length=max_mel_tokens)
            # print(codes)
            # print(codes.shape)
            codes = codes[:, :-2]
            num_token_infer = codes.shape[-1]

            latent = gpt(auto_conditioning, text_tokens,
                         torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                         torch.tensor([codes.shape[-1] * gpt.mel_length_compression], device=text_tokens.device),
                         cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                         return_latent=True, clip_inputs=False, is_infer=True)

            wav, _ = bigvgan(latent, auto_conditioning.transpose(1,2))
            wav = wav.squeeze(1).cpu()

            wav = 32767 * wav 
            torch.clip(wav, -32767.0, 32767.0)
            print(wav.shape)
            wavs.append(wav)

            wav = torch.cat(wavs, dim=1)
            torchaudio.save('output_dub/{}/{}_{}_{}.wav'.format(case, utt, str(num_token_tar).zfill(3), str(num_token_infer).zfill(3)), wav.type(torch.int16), 24000)
            print('output_dub/{}/{}_{}_{}.wav'.format(case, utt, str(num_token_tar).zfill(3), str(num_token_infer).zfill(3)))
