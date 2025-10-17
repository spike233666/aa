import torchaudio
import re
import torch
import torch.nn.functional as F

import numpy as np
from omegaconf import OmegaConf
from startts.gpt.model import UnifiedVoice
from startts.vqvae.xtts_dvae import DiscreteVAE
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.checkpoint import load_checkpoint

from startts.diffusion.aa_model import AA_diffusion
from startts.utils.diffusion import SpacedDiffusion, space_timesteps, get_named_beta_schedule
from startts.diffusion.aa_model import do_spectrogram_diffusion, normalize_tacotron_mel
from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from vocos import Vocos
from pypinyin import lazy_pinyin, Style

config = 'config.yaml'
device = 'cuda:3'

cfg = OmegaConf.load(config)

## load vqvae model ##
dvae = DiscreteVAE(**cfg.vqvae)
dvae_path = cfg.dvae_checkpoint
load_checkpoint(dvae, dvae_path)
dvae = dvae.to(device)
dvae.eval()
print(">> vqvae weights restored from:", dvae_path)

## load gpt model ##
gpt = UnifiedVoice(**cfg.gpt)
gpt_path = cfg.gpt_checkpoint
load_checkpoint(gpt, gpt_path)
gpt = gpt.to(device)
gpt.eval()
print(">> GPT weights restored from:", gpt_path)
gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)

## load diffusion model ##
diffusion = AA_diffusion(cfg)
diffusion_path = cfg.diffusion_checkpoint
load_checkpoint(diffusion, diffusion_path)
diffusion = diffusion.to(device)
diffusion.eval()
print(">> diffusion weights restored from:", diffusion_path)

vocos = Vocos.from_pretrained(cfg.vocoder_model)
diffuser = SpacedDiffusion(use_timesteps=space_timesteps(1000, [50]), model_mean_type='epsilon',
                           model_var_type='learned_range', loss_type='mse', betas=get_named_beta_schedule('linear', 1000),
                           conditioning_free=True, conditioning_free_k=2., sampler='dpm++2m')

cond_audio = '/speechfs01/data/tts/opensource/baker_BZNSYP/Wave/002650.wav'
# pypinyin
text = "天空上，火幕蔓延而开，将方圆数以千万计的人类尽数笼罩。而在火幕扩散时，那绚丽火焰之中的人影也是越来越清晰，片刻后，火焰减弱而下，一道黑衫身影，便是清楚的出现在了这片天地之间。"
text = "tian1 kong1 shang4 , huo3 mu4 man4 yan2 er2 kai1 , jiang1 fang1 yuan2 shu4 yi3 qian1 wan4 ji4 de5 ren2 lei4 jin4 shu4 long3 zhao4 . er2 zai4 huo3 mu4 kuo4 san4 shi2 , na4 xvan4 li4 huo3 yan4 zhi1 zhong1 de5 ren2 ying3 ye3 shi4 yue4 lai2 yue4 qing1 xi1 , pian4 ke4 hou4 , huo3 yan4 jian3 ruo4 er2 xia4 , yi2 dao4 hei1 shan1 shen1 ying3 , bian4 shi4 qing1 chu5 de5 chu1 xian4 zai4 le5 zhe4 pian4 tian1 di5 zhi1 jian1 ."

audio, sr = torchaudio.load(cond_audio)
if audio.shape[0] > 1:
    audio = audio[0].unsqueeze(0)
audio = torchaudio.transforms.Resample(sr, 24000)(audio)
cond_mel = MelSpectrogramFeatures()(audio).to(device)
print(f"cond_mel shape: {cond_mel.shape}")
diffusion_conditioning = normalize_tacotron_mel(cond_mel)

auto_conditioning = cond_mel
tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])

punctuation = ["!", "?", ".", ";", "！", "？", "。", "；"]
pattern = r"(?<=[{0}])\s*".format("".join(punctuation))
sentences = [i for i in re.split(pattern, text) if i.strip() != ""]
print(sentences)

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
wavs = []
wavs1 = []
for sent in sentences:
    sent = sent.strip().lower()
    print(sent)
    cleand_text = sent
    text_tokens = torch.IntTensor(tokenizer.encode(cleand_text)).unsqueeze(0).to(device)
    # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
    text_tokens = F.pad(text_tokens, (1, 0), value=0)
    text_tokens = F.pad(text_tokens, (0, 1), value=1)
    text_tokens = text_tokens.to(device)
    print(text_tokens)
    print(text_tokens.shape)
    with torch.no_grad():
        codes = gpt.inference_speech(auto_conditioning, text_tokens,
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
        print(codes.shape)
        mel1, _ = dvae.decode(codes)
        wav1 = vocos.decode(mel1.detach().cpu())
        # torchaudio.save('gen1.wav',wav1.detach().cpu(), 24000)
        wav1 = 32767 / max(0.01, torch.max(torch.abs(wav1))) * 1.0 * wav1.detach()
        torch.clip(wav1, -32767.0, 32767.0)
        wavs1.append(wav1)

        latent = gpt(auto_conditioning, text_tokens,
                     torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                     torch.tensor([codes.shape[-1] * gpt.mel_length_compression], device=text_tokens.device),
                     cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                     return_latent=True, clip_inputs=False).transpose(1, 2)
        print(latent.shape)

        upstride = gpt.mel_length_compression / 256
        mel = do_spectrogram_diffusion(diffusion, diffuser, latent, diffusion_conditioning, upstride,
                                       temperature=1.0).detach().cpu()
        wav = vocos.decode(mel)
        wav = 32767 / max(0.01, torch.max(torch.abs(wav))) * 1.0 * wav.detach()
        torch.clip(wav, -32767.0, 32767.0)
        wavs.append(wav)

wav1 = torch.cat(wavs1, dim=1)
torchaudio.save('gen1.wav', wav1.type(torch.int16), 24000)
#torchaudio.save('gen1.wav', wav1, 24000)

wav = torch.cat(wavs, dim=1)
torchaudio.save('gen.wav', wav.type(torch.int16), 24000)

