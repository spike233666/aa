import torchaudio
import os
import re
import torch
import torch.nn.functional as F

import json
import numpy as np
from omegaconf import OmegaConf
import sentencepiece as spm 

from startts.gpt.model import UnifiedVoice
from startts.vqvae.xtts_dvae import DiscreteVAE
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.checkpoint import load_checkpoint
from startts.BigVGAN.models import BigVGAN as Generator

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.utils.utils import tokenize_by_CJK_char
from pypinyin import lazy_pinyin, Style

model_dir = '202410'
config = '202501/config.yaml'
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
gpt = UnifiedVoice(**cfg.gpt)
gpt_path = os.path.join(model_dir, cfg.gpt_checkpoint)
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


cond_audio = '/speechfs01/users/siyi/data/MeiShi/speak/ZH/wav/0002_000228.wav'
cond_audio = '/speechfs01/data/tts/opensource/baker_BZNSYP/Wave/002650.wav'

# pypinyin
text = "ren2 jian1 deng1 huo3 dao4 ying4 hu2 zhong1 , ta1 de5 ke3 wang4 rang4 jing4 shui3 fan4 qi3 lian2 yi1 . ruo4 dai4 jia4 zhi3 shi4 gu1 du2 , na4 jiu4 rang4 zhe4 fen4 yuan4 wang4 si4 yi4 liu2 tang3 . liu2 ru4 ta1 suo3 zhu4 shi4 de5 shi4 jian1 , ye3 liu2 ru4 ta1 ru2 hu2 shui3 ban1 cheng2 che4 de5 mu4 guang1 ."
text = "jie1 xia4 lai5 gei3 da4 jia1 jie4 shao5 yi2 ge5 tuan2 gou4 chan2 pin3 - - shen1 zhen4 lv4 jing3 jiu3 dian4 yi4 wan3 jia1 shuang1 ren2 xia4 wu3 cha2 . shou3 xian1 , rang4 wo3 men5 lai2 kan4 kan5 zhe4 ge5 tuan2 gou4 de5 jia4 ge2 , zhe4 ge5 tuan2 gou4 bao1 han2 de5 fang2 jian1 men2 shi4 jia4 shi4 mei2 wan3 yi1 qian1 ba1 bai3 ba1 shi2 ba1 yuan2 , zhi2 bo1 jian1 shou4 jia4 yi4 wan3 zhu4 su4 jia1 qi2 ta1 xiang4 mu4 zhi3 xv1 yao4 yi1 qian1 liu4 bai3 yi1 shi2 ba1 yuan2 . jie1 xia4 lai5 , wo3 men5 lai2 xiang2 xi4 jie4 shao5 yi2 xia4 zhe4 ge5 tuan2 gou4 de5 ge4 ge5 xiang4 mu4 . shou3 xian1 shi4 zhu4 su4 xiang4 mu4 , fang2 xing2 you3 gao1 ji2 shuang1 chuang2 fang2 huo4 gao1 ji2 da4 chuang2 fang2 , ke3 ren4 xvan3 qi2 zhong1 yi2 ge5 fang2 xing2 . zhe4 liang2 zhong3 fang2 xing2 dou1 you3 san1 shi2 ba1 ping2 mi3 de5 mian4 ji1 , wei4 yu2 ba1 dao4 shi2 er4 ceng2 , shi4 ye3 kai1 kuo4 , fang2 jian1 nei4 you3 chuang1 hu5 , ke2 yi3 xin1 shang3 shi4 wai4 de5 cheng2 jing3 huo4 hua1 yuan2 jing3 , wu2 lun4 shi4 shang1 wu4 chu1 chai1 hai2 shi4 xiu1 xian2 lv3 you2 , dou1 neng2 man3 zu2 nin2 de5 xv1 qiu2 . qi2 ci4 shi4 shuang1 ren2 xia4 wu3 cha2 xiang4 mu4 , zhe4 ge5 xiang4 mu4 bao1 han2 le5 jing1 mei3 de5 xia4 wu3 cha2 tao4 can1 , rang4 nin2 he2 nin2 de5 ban4 lv3 ke2 yi3 zai4 jiu3 dian4 nei4 xiang3 shou4 mei3 shi2 de5 tong2 shi2 , gan3 shou4 dao4 jiu3 dian4 de5 wen1 xin1 he2 shu1 shi4 ."
text = "qing4 li4 si4 nian2 chun1 , teng2 zi5 jing1 zhe2 shou3 ba1 ling2 jvn4 . yue4 ming2 nian2 , zheng4 tong1 ren2 he2 , bai3 fei4 jv4 xing1 , nai3 chong2 xiu1 yue4 yang2 lou2 , zeng1 qi2 jiu4 zhi4 , ke4 tang2 xian2 jin1 ren2 shi1 fu4 yu2 qi2 shang4 , shu2 yu3 zuo4 wen2 yi3 ji4 zhi1 . yu3 guan1 fu1 ba1 ling2 sheng4 zhuang4 , zai4 dong4 ting2 yi4 hu2 . xian2 yuan3 shan1 , tun1 chang2 jiang1 , hao4 hao4 shang1 shang1 , heng2 wu2 ji4 ya2 , zhao1 hui1 xi1 yin1 , qi4 xiang4 wan4 qian1 , ci3 ze2 yue4 yang2 lou2 zhi1 da4 guan1 ye3 , qian2 ren2 zhi1 shu4 bei4 yi3 . ran2 ze2 bei3 tong1 wu1 xia2 , nan2 ji2 xiao1 xiang1 , qian1 ke4 sao1 ren2 , duo1 hui4 yu2 ci3 , lan3 wu4 zhi1 qing2 , de5 wu2 yi4 hu1 ?"
text = "tian1 kong1 shang4 , huo3 mu4 man4 yan2 er2 kai1 , jiang1 fang1 yuan2 shu4 yi3 qian1 wan4 ji4 de5 ren2 lei4 jin4 shu4 long3 zhao4 . er2 zai4 huo3 mu4 kuo4 san4 shi2 , na4 xvan4 li4 huo3 yan4 zhi1 zhong1 de5 ren2 ying3 ye3 shi4 yue4 lai2 yue4 qing1 xi1 , pian4 ke4 hou4 , huo3 yan4 jian3 ruo4 er2 xia4 , yi2 dao4 hei1 shan1 shen1 ying3 , bian4 shi4 qing1 chu5 de5 chu1 xian4 zai4 le5 zhe4 pian4 tian1 di5 zhi1 jian1 ."
text = "We present Open-Sora, an initiative dedicated to efficiently produce high-quality video and make the model, tools and contents accessible to all. By embracing open-source principles, "
text = "天空上，火幕蔓延而开，将方圆数以千万计的人类尽数笼罩. 而在火幕扩散时，那绚丽火焰之中的人影也是越来越清晰，片刻后，火焰减弱而下，一道黑衫身影，便是清楚的出现在了这片天地之间."
text = "下面的列表罗列出了各种各样的制造工艺."


audio, sr = torchaudio.load(cond_audio)
if audio.shape[0] > 1:
    audio = audio[0].unsqueeze(0)
audio = torchaudio.transforms.Resample(sr, 24000)(audio)
cond_mel = MelSpectrogramFeatures()(audio).to(device)
print(f"cond_mel shape: {cond_mel.shape}")

auto_conditioning = cond_mel

use_spm = False
use_bbpe = False
use_bpe = False

if 'gpt_vocab' in cfg.dataset:
    tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])
else:
    tokenizer = spm.SentencePieceProcessor()
    tokenizer.load(cfg.dataset['bpe_model'])
    use_bpe = True
    use_spm = True
    char_ratio = cfg.dataset['char_ratio'] if 'char_ratio' in cfg.dataset else 0.5 
    pinyin_ratio_sen = cfg.dataset['pinyin_ratio_sen'] if 'pinyin_ratio_sen' in cfg.dataset else 0.2 

punctuation = ["!", "?", ".", ";", "！", "？", "。", "；"]
pattern = r"(?<=[{0}])\s*".format("".join(punctuation))
sentences = [i for i in re.split(pattern, text) if i.strip() != ""]
print(sentences)

top_p = .8
top_k = 30
temperature = 1.0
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
    print(sent)
    #sent = " ".join([char for char in sent.upper()]) if lang == "ZH" else sent.upper()
    cleand_text = tokenize_by_CJK_char(sent)
    #cleand_text = "他 那 像 HONG3 小 孩 似 的 话 , 引 得 人 们 HONG1 堂 大 笑 , 大 家 听 了 一 HONG3 而 散 ."
    print(cleand_text)
    text_tokens = torch.IntTensor(tokenizer.encode(cleand_text)).unsqueeze(0).to(device)

    # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
    #text_tokens = F.pad(text_tokens, (1, 0), value=0)
    #text_tokens = F.pad(text_tokens, (0, 1), value=1)
    text_tokens = text_tokens.to(device)
    print(text_tokens)
    print(f"text_tokens shape: {text_tokens.shape}")
    text_token_syms = [tokenizer.IdToPiece(idx) for idx in text_tokens[0].tolist()]
    print(text_token_syms)
    text_len = [text_tokens.size(1)]
    text_len = torch.IntTensor(text_len).to(device)
    print(text_len)

    dur = 0
    if dur > 0:
        num_codes = int(dur * 24 * 1000 / gpt.mel_length_compression)
        num_codes = torch.tensor([num_codes], device=device)
        use_speeds = num_codes > 0
    else:
        num_codes = None
        use_speeds = None

    with torch.no_grad():
        codes = gpt.inference_speech(auto_conditioning, text_tokens,
                                    cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                    #text_lengths=text_len,
                                    num_codes=num_codes,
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
        print(f"codes shape: {codes.shape}")
        codes = codes[:, :-2]

        #latent, text_lens_out, code_lens_out = \
        latent = gpt(auto_conditioning, text_tokens,
                    torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                    torch.tensor([codes.shape[-1] * gpt.mel_length_compression], device=text_tokens.device),
                    use_speeds=use_speeds,
                    cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                    return_latent=True, clip_inputs=False)
        latent = latent.transpose(1, 2)
        '''
        latent_list = []
        for lat, t_len in zip(latent, text_lens_out):
            lat = lat[:, t_len:]
            latent_list.append(lat)
        latent = torch.stack(latent_list)
        print(f"latent shape: {latent.shape}")
        '''

        wav, _ = bigvgan(latent.transpose(1, 2), auto_conditioning.transpose(1, 2))
        wav = wav.squeeze(1).cpu()

        wav = 32767 * wav
        torch.clip(wav, -32767.0, 32767.0)
        print(f"wav shape: {wav.shape}")
        #wavs.append(wav[:, :-512])
        wavs.append(wav)


wav = torch.cat(wavs, dim=1)
torchaudio.save('gen.wav', wav.type(torch.int16), 24000)

