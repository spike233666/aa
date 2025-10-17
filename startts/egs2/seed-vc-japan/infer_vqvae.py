"""
 * Copyright 2018 Bilibili Holding Limited
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
"""
import os
os.environ['HF_HUB_CACHE'] = '../seedvc-bak/checkpoints/hf_cache'
import argparse
import glob

import random
import torch
import torch.nn.functional as F
import torch.nn as nn
import torchaudio
import re
import time
import math
import numpy as np
import json
from omegaconf import OmegaConf
import librosa
# from vocos.feature_extractors import EncodecFeatures
from xtts_dvae import DiscreteVAE

from scipy.io.wavfile import read

import soundfile as sf

# import safetensors
from transformers import SeamlessM4TFeatureExtractor
from huggingface_hub import hf_hub_download
from startts.egs2.emo.maskgct_utils import build_semantic_model, build_semantic_codec, load_config

import yaml

from modules.commons import recursive_munch, load_checkpoint2, MyModel
from modules.audio import mel_spectrogram
from modules.campplus.DTDNN import CAMPPlus
from modules.bigvgan import bigvgan
from startts.utils.checkpoint import load_checkpoint

from scipy.io.wavfile import write

MAX_WAV_VALUE = 32767.0



class S2WAV():
    def __init__(self, s2mel_config_path, s2mel_path):

        self.dtype = None
        self.use_cuda = True

        self.extract_features = SeamlessM4TFeatureExtractor.from_pretrained(
            "facebook/w2v-bert-2.0"
            )
        semantic_model, semantic_mean, semantic_std = build_semantic_model('/speechfs03/users/siyi/Amphion/models/tts/maskgct/ckpt/wav2vec2bert_stats.pt')

        '''
        maskgct_cfg_path = 'checkpoints/indextts/maskgct.json' 
        maskgct_cfg = load_config(maskgct_cfg_path)
        semantic_codec = build_semantic_codec(maskgct_cfg.model.semantic_codec)
        semantic_code_ckpt = hf_hub_download(
            "amphion/MaskGCT", filename="semantic_codec/model.safetensors"
        )
        _log.info('>> semantic_code_ckpt: {}'.format(semantic_code_ckpt))
        # load semantic codec
        safetensors.torch.load_model(semantic_codec, semantic_code_ckpt)
        '''


        # load s2mel
        config = yaml.safe_load(open(s2mel_config_path, "r"))
        model_params = recursive_munch(config["model_params"])
        model_params.dit_type = 'DiT'
        s2mel = MyModel(model_params, use_gpt_latent=True, gpt_dim=512)
        s2mel, _, _, _ = load_checkpoint2(
            s2mel,
            None,
            s2mel_path,
            load_only_params=True,
            ignore_modules=[],
            is_distributed=False,
        )
        s2mel.eval()
        print(">> config info: s2mel weights restored from: {}".format(s2mel_path))
        

        # load campplus_model
        campplus_ckpt_path = hf_hub_download(
            "funasr/campplus", filename="campplus_cn_common.bin"
        )
        campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
        campplus_model.eval()
        print(">> config info: campplus_model weights restored from: {}".format(campplus_ckpt_path))


        # load vocoder
        bigvgan_name = model_params.vocoder.name
        bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False)
        # remove weight norm in the model and set to eval mode
        bigvgan_model.remove_weight_norm()
        bigvgan_model = bigvgan_model.eval()
        vocoder = bigvgan_model.eval()


        ## load vqvae model ##
        gpt_cfg = OmegaConf.load('/speechfs03/users/siyi/online/startts/startts/egs2/base_vqvae/config_scode_speed.yaml')
        dvae = DiscreteVAE(**gpt_cfg['vqvae'])
        dvae_path = '/speechfs03/users/siyi/exp/newword/startts/startts/examples/vqvae/exp/vqvae_scode/epoch_9.pth'
        load_checkpoint(dvae, dvae_path)
        dvae = dvae.eval()
        print('load dvae from {}'.format(dvae_path))



        if self.use_cuda:
            vocoder = vocoder.cuda()
            semantic_model = semantic_model.cuda()
            semantic_mean = semantic_mean.cuda()
            semantic_std = semantic_std.cuda()
            s2mel = s2mel.cuda()
            s2mel.models['cfm'].estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
            campplus_model = campplus_model.cuda()
            dvae = dvae.cuda()


        self.vocoder = vocoder
        self.semantic_model = semantic_model
        self.semantic_mean = semantic_mean
        self.semantic_std = semantic_std
        self.s2mel = s2mel
        self.campplus_model = campplus_model
        self.dvae = dvae

        mel_fn_args = {
            "n_fft": config['preprocess_params']['spect_params']['n_fft'],
            "win_size": config['preprocess_params']['spect_params']['win_length'],
            "hop_size": config['preprocess_params']['spect_params']['hop_length'],
            "num_mels": config['preprocess_params']['spect_params']['n_mels'],
            "sampling_rate": config["preprocess_params"]["sr"],
            "fmin": config['preprocess_params']['spect_params'].get('fmin', 0),
            "fmax": None if config['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
            "center": False
        }
        self.mel_fn = lambda x: mel_spectrogram(x, **mel_fn_args) 
        print('mel_fn_args: ', mel_fn_args)


    @torch.no_grad()
    def get_emb(self, input_features, attention_mask):
        vq_emb = self.semantic_model(
            input_features=input_features,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        feat = vq_emb.hidden_states[17]  # (B, T, C)
        feat = (feat - self.semantic_mean) / self.semantic_std
        return feat

    def infer(self, indir, ref_wav, outdir):
        if 1:
            audio, sr = librosa.load(ref_wav)
            audio = audio[: 25 * sr]
            audio = torch.tensor(audio).unsqueeze(0)
            audio_22k = torchaudio.transforms.Resample(sr, 22050)(audio)
            audio_16k = torchaudio.transforms.Resample(sr, 16000)(audio)

            # spk prompt
            inputs = self.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
            input_features = inputs["input_features"]
            attention_mask = inputs["attention_mask"]
            if self.use_cuda:
                input_features = input_features.cuda()
                attention_mask = attention_mask.cuda()
            spk_cond_emb = self.get_emb(input_features, attention_mask)


            # _, S_ref = self.semantic_codec.quantize(spk_cond_emb)
            S_ref, _ = self.dvae.get_codebook_indices(spk_cond_emb.transpose(1,2))
            ref_mel = self.mel_fn(audio_22k.to(spk_cond_emb.device).float())
            print('ref_mel.size: ', ref_mel.shape)
            ref_target_lengths = torch.LongTensor([ref_mel.size(2)]).to(ref_mel.device)
            feat = torchaudio.compliance.kaldi.fbank(audio_16k.to(ref_mel.device),
                                              num_mel_bins=80,
                                              dither=0,
                                              sample_frequency=16000)
            feat = feat - feat.mean(dim=0, keepdim=True) # feat2另外一个滤波器能量组特征[922, 80]
            style = self.campplus_model(feat.unsqueeze(0)) #参考音频的全局style2[1,192]

            prompt_condition = self.s2mel.models['length_regulator'](S_ref,
                                                                    ylens=ref_target_lengths,
                                                                    n_quantizers=3,
                                                                    f0=None)[0]
            print('prompt_condition.size: ', prompt_condition.shape)


        vq_paths = glob.glob('{}/*_vq.pt'.format(indir))
        for sinfer_path in vq_paths:
            S_code = torch.load(sinfer_path).cuda()
            S_infer = self.dvae.codebook.embed_code(S_code)
            # S_infer = S_infer.transpose(1,2)
            print(S_infer.shape)
            code_lens = torch.tensor([S_infer.size(1)]).long().cuda()
            print(code_lens)
            target_lengths = (code_lens * 3.45).long()


            latent_path = sinfer_path.replace('_vq.pt', '_latent.pt')
            print(latent_path)
            latent = torch.load(latent_path).cuda()
            latent = latent.unsqueeze(0).transpose(1,2)
            latent = self.s2mel.models['gpt_layer'](latent)
            print(latent.shape)
            S_infer = S_infer + latent


            cond = self.s2mel.models['length_regulator'](S_infer,
                                                        ylens=target_lengths,
                                                        n_quantizers=3,
                                                        f0=None)[0]
            cat_condition = torch.cat([prompt_condition, cond], dim=1)

            diffusion_steps=25
            inference_cfg_rate=0.7
            # with torch.no_grad():
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            fp16 = False
            with torch.autocast(device_type=device.type, dtype=torch.float16 if fp16 else torch.float32):
                vc_target = self.s2mel.models['cfm'].inference(cat_condition,
                                                           torch.LongTensor([cat_condition.size(1)]).to(cond.device),
                                                           ref_mel, style, None, diffusion_steps,
                                                           inference_cfg_rate=inference_cfg_rate)
                vc_target = vc_target[:, :, ref_mel.size(-1):]
            print(f"vc_target shape: {vc_target.shape}")
            print(target_lengths)

            with torch.no_grad():
                wav = self.vocoder(vc_target.float()).squeeze().unsqueeze(0)
            print(f"wav shape: {wav.shape}")

            audio = wav * MAX_WAV_VALUE
            audio_out = []
            for audio_a, len_ in zip(audio, target_lengths):
                audio_a = audio_a[: len_ * 256  - 100]
                audio_out.append(audio_a.cpu().numpy().astype(np.int16))
            audio_out = np.hstack(audio_out)
            audio_out = audio_out.reshape(1, -1)
            print(audio_out.shape)

            out_path = '{}/{}'.format(outdir, os.path.basename(sinfer_path).replace('.pt', '.wav'))
            write(out_path, 22050, audio_out[0])


def get_args():
    parser = argparse.ArgumentParser(description='infer s2mel')
    parser.add_argument(
        "--s2mel_config_path",
        type=str,
        default='configs/presets/config_dit_mel_seed_uvit_vqvae.yml',
    )

    parser.add_argument(
        "--s2mel_path",
        type=str,
        default='runs/output-gpt-speed-wos-vqvae/bak/DiT_epoch_00000_step_05000.pth',
    )

    parser.add_argument(
        "--indir",
        type=str,
        default='/speechfs03/users/siyi/online/startts/startts/egs2/base_vqvae/output/gpt_speed',
    )

    parser.add_argument(
        "--ref_wav",
        type=str,
        default='/speechfs01/users/siyi/data/senqiroles/24k/NanHuangLongYiDou/speak/ZH/wav/01_000011.wav',
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default='out_vqvae_speed',
    )


    args, _ = parser.parse_known_args()

    return args



if __name__ == '__main__':
    args = get_args()

    infer_pipe = S2WAV(args.s2mel_config_path, args.s2mel_path)
    os.makedirs(args.outdir, exist_ok=True)
    infer_pipe.infer(args.indir, args.ref_wav, args.outdir)
