import torchaudio
import os
import re
import torch
import torch.nn.functional as F
import sentencepiece as spm
import sys
startts_root = ''

import json
import numpy as np
import argparse
from omegaconf import OmegaConf
from accelerate import load_checkpoint_and_dispatch

from model_scode import UnifiedVoice
from startts.vqvae.xtts_dvae import DiscreteVAE
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.checkpoint import load_checkpoint
from startts.BigVGAN.models import BigVGAN as Generator
from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.utils.utils import tokenize_by_CJK_char
# from pypinyin import lazy_pinyin, Style

import librosa
from huggingface_hub import hf_hub_download
import json5
from transformers import SeamlessM4TFeatureExtractor
import safetensors
from startts.egs2.emo.maskgct_utils import build_semantic_model, build_semantic_codec, load_config, build_s2a_model, build_acoustic_codec, Inference_Pipeline
import soundfile as sf

from text_process import SponBehavior
from tokenizer import get_tokenizer

class Inference_GPT:
    def __init__(self, gpt_path):
        model_dir = '202502'
        config = 'config_scode_gpt.yaml'
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        cfg = OmegaConf.load(config)
        
        
        ## load tokenizer ##
        use_spm = False
        use_bbpe = False
        use_bpe = False

        if 'gpt_vocab' in cfg.dataset:
            tokenizer = VoiceBpeTokenizer(os.path.join(model_dir, cfg.dataset['gpt_vocab']))
        else:
            # tokenizer = spm.SentencePieceProcessor()
            # tokenizer.load(os.path.join(model_dir, cfg.dataset['bpe_model']))
            tokenizer = get_tokenizer(multilingual=True)
            use_bpe = True
            use_spm = True
            char_ratio = cfg.dataset['char_ratio'] if 'char_ratio' in cfg.dataset else 0.5
            pinyin_ratio_sen = cfg.dataset['pinyin_ratio_sen'] if 'pinyin_ratio_sen' in cfg.dataset else 0.2
        self.tokenizer = tokenizer


        ## load gpt model ##
        cfg_ = OmegaConf.load('config_scode_gpt.yaml')
        gpt = UnifiedVoice(**cfg_.gpt)
        load_checkpoint(gpt, gpt_path)
        gpt = gpt.to(device)
        gpt.eval()
        print(">> GPT weights restored from:", gpt_path)
        gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)
        self.gpt = gpt


        ## load maskgct module ##
        maskgct_cfg_path = "/speechfs03/users/siyi/Amphion/models/tts/maskgct/config/maskgct.json"
        maskgct_cfg = load_config(maskgct_cfg_path)

        self.extract_features = SeamlessM4TFeatureExtractor.from_pretrained(
            "facebook/w2v-bert-2.0"
        )
        semantic_model, semantic_mean, semantic_std = build_semantic_model('/speechfs03/users/siyi/Amphion/models/tts/maskgct/ckpt/wav2vec2bert_stats.pt')

        semantic_codec = build_semantic_codec(maskgct_cfg.model.semantic_codec)
        # download semantic codec ckpt
        semantic_code_ckpt = hf_hub_download(
            "amphion/MaskGCT", filename="semantic_codec/model.safetensors"
        )
        print('>> semantic_code_ckpt: ', semantic_code_ckpt)
        # load semantic codec
        safetensors.torch.load_model(semantic_codec, semantic_code_ckpt)
        semantic_model = semantic_model.to(device)
        semantic_codec = semantic_codec.to(device)


        # build acoustic codec
        codec_encoder, codec_decoder = build_acoustic_codec(
            maskgct_cfg.model.acoustic_codec, device
        )
        # download acoustic codec ckpt
        codec_encoder_ckpt = hf_hub_download(
            "amphion/MaskGCT", filename="acoustic_codec/model.safetensors"
        )
        codec_decoder_ckpt = hf_hub_download(
            "amphion/MaskGCT", filename="acoustic_codec/model_1.safetensors"
        )
        # load acoustic codec
        load_checkpoint_and_dispatch(codec_encoder, codec_encoder_ckpt, device_map={"": device})
        load_checkpoint_and_dispatch(codec_decoder, codec_decoder_ckpt, device_map={"": device})


        # build s2a model
        s2a_model_1layer = build_s2a_model(maskgct_cfg.model.s2a_model.s2a_1layer, device)
        s2a_model_full = build_s2a_model(maskgct_cfg.model.s2a_model.s2a_full, device)
        # download s2a model ckpt
        s2a_1layer_ckpt = hf_hub_download(
            "amphion/MaskGCT", filename="s2a_model/s2a_model_1layer/model.safetensors"
        )
        s2a_full_ckpt = hf_hub_download(
            "amphion/MaskGCT", filename="s2a_model/s2a_model_full/model.safetensors"
        )
        # load s2a model
        safetensors.torch.load_model(s2a_model_1layer, s2a_1layer_ckpt)
        safetensors.torch.load_model(s2a_model_full, s2a_full_ckpt)
        
        self.maskgct_pipline = Inference_Pipeline(semantic_model, semantic_codec, semantic_mean, semantic_std, codec_encoder, codec_decoder, s2a_model_1layer, s2a_model_full)

        self.text_process = SponBehavior()
        
        
    def infer(self, spk_cond_audio, test=False):
        
        ## spk prompt ##
        audio, _ = librosa.load(spk_cond_audio, sr=16000)
        inputs = self.extract_features(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs["input_features"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        cond_emb = self.maskgct_pipline.get_emb(input_features, attention_mask)
        auto_conditioning = cond_emb
        cond_scode = self.maskgct_pipline.get_scode(cond_emb)


        ## infer ##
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
        # with open('filelists/val.list') as f:
        # with open('/speechfs01/users/xuanwu/tts/work2024/startts/s2/filelists/val.list') as f:
        with open('/speechfs02/users/liyunpei/startts/startts/egs2/japan/filelists/test.list') as f:
            lines = f.readlines()

        for i, sent in enumerate(lines):
            if not test:
                wavs = []
                cs = sent.strip().split('|')
                text = self.text_process.clean_pattern.sub(lambda x: self.text_process.rep_map[x.group()], cs[0])
            else:
                text = sent.strip()
                cs = [i]

            pattern = r"([!?…,.'-])([,.])"
            repl = r"\g<1>"
            text = re.sub(pattern, repl, text.replace('#4', '.').replace('#1', ' ').replace('#2', ' ').replace('#3', ' ').replace('%', ' ').replace('/', ' ').replace('——', ','))
            print(text)

            cleand_text = tokenize_by_CJK_char(text)
            print(cleand_text)
            text_tokens = torch.IntTensor(self.tokenizer.encode(text='<|ja|>'+cleand_text, allowed_special='all')).unsqueeze(0).to(self.device)

            # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
            # text_tokens = F.pad(text_tokens, (1, 0), value=0)
            text_tokens = F.pad(text_tokens, (0, 1), value=1)
            text_tokens = text_tokens.to(self.device)
            # print(text_tokens)
            # print(text_tokens.shape)

            with torch.no_grad():
                codes = self.gpt.inference_speech(auto_conditioning, text_tokens,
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

                print('----')
                print(codes)
                # codes = codes[:, :-1]
                for code in codes:
                    if 8193 not in code:
                        # code_lens.append(len(code))
                        code_lens = len(code)
                    else:
                        len_ = (code == 8193).nonzero(as_tuple=False)[0]+1
                        code_lens = len_-1
                codes = codes[:, :code_lens] 
                print(codes)

                vq = self.maskgct_pipline.semantic_codec.quantizer.vq2emb(codes.unsqueeze(1))
                # torch.save(vq.cpu(), 'output/0730_test/{}_vq.pt'.format(i))

                scode_infer = codes
                combine_semantic_code = torch.cat([cond_scode, scode_infer], dim=-1)
                recovered_audio = self.maskgct_pipline.s2a_inference(
                    prompt_speech_path=spk_cond_audio,
                    combine_semantic_code=combine_semantic_code
                    )
                sf.write('output/0730_test/{}.wav'.format(i), recovered_audio[:-480], 24000)
        return

                
def get_args():
    parser = argparse.ArgumentParser(description='infer gpt')
    parser.add_argument(
        "-spk",
        "--spk",
        type=str,
        # default='emoref/b-sad.wav',
        # default='/speechfs01/users/siyi/data/DB6/sad/ZHEN/wav/230001.wav',
        # default='/speechfs01/data/tts/opensource/baker_BZNSYP/Wave/001891.wav',
        default='/speechfs02/users/liyunpei/emilia/ja/JA_B00000/JA_B00000_S00080/mp3/JA_B00000_S00080_W000132.mp3'
    )

    parser.add_argument(
        "-gpt",
        "--gpt_ckpt",
        type=str,
        # default='/speechfs03/users/siyi/exp/newword/startts/startts/examples/ftchar/exp/gpt_scode/checkpoint_22000.pth',
        # default='exp/gpt_scode/epoch_0.pth',
        default='/speechfs02/users/liyunpei/startts/startts/egs2/japan/exp/epoch_1.pth',
        help='gpt checkpoint file',
    )

    args, _ = parser.parse_known_args()

    return args


if __name__ == '__main__':
    args = get_args()

    ref_spk_wav = args.spk

    gpt_path = args.gpt_ckpt

    print('Reference wav path: ', ref_spk_wav)
    print('Loaded checkpoint path: ', gpt_path)

    infer_pipe = Inference_GPT(gpt_path)
    infer_pipe.infer(ref_spk_wav, test=False)
