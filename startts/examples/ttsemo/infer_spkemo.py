import torchaudio
import os
import re
import torch
import torch.nn.functional as F

import argparse
import json
import numpy as np
from omegaconf import OmegaConf
from model_spkemo import UnifiedVoice
from startts.vqvae.xtts_dvae import DiscreteVAE
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.checkpoint import load_checkpoint
from startts.BigVGAN.models import BigVGAN as Generator

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
# from pypinyin import lazy_pinyin, Style

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

from dataset import label2num

from vocos import Vocos
from vocos.feature_extractors import EncodecFeatures



class Inference_GPT:
    def __init__(self, gpt_path, bigvgan_path):
        
        model_dir = '202410'
        config = '202410/config.yaml'
        device = 'cuda:0'
        self.device = device

        cfg = OmegaConf.load(config)

        ## load vqvae model ##
        dvae = DiscreteVAE(**cfg.vqvae)
        dvae_path = os.path.join(model_dir, cfg.dvae_checkpoint)
        load_checkpoint(dvae, dvae_path)
        dvae = dvae.to(device)
        dvae.eval()
        print(">> vqvae weights restored from:", dvae_path)
        self.dvae = dvae

        ## load gpt model ##
        cfg_ = OmegaConf.load('config_ft_gpt.yaml')
        gpt = UnifiedVoice(**cfg_.gpt)
#         gpt_path = 'exp/gpt/epoch_200.pth'
        load_checkpoint(gpt, gpt_path)
        gpt = gpt.to(device)
        gpt.eval()
        print(">> GPT weights restored from:", gpt_path)
        gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)
        self.gpt = gpt

        ## load vocoder ##
        bigvgan = Generator(cfg.bigvgan)
#         bigvgan_path = os.path.join(model_dir, cfg.bigvgan_checkpoint) 
        vocoder_dict = torch.load(bigvgan_path, map_location='cpu')
        bigvgan.load_state_dict(vocoder_dict['generator'])
        bigvgan = bigvgan.to(device)
        bigvgan.eval()
        print(">> bigvgan weights restored from:", bigvgan_path)
        self.bigvgan = bigvgan

        ## load vocos model ##
        self.vocos = Vocos.from_hparams('/speechfs01/users/siyi/gitlab/startts-use/startts/gpt/checkpoints/xtts/vocos-mel-24khz/config.yaml')
        self.vocos_state_dict = torch.load('/speechfs01/users/siyi/gitlab/startts-use/startts/gpt/checkpoints/xtts/vocos-mel-24khz/pytorch_model.bin', map_location="cpu")
        if isinstance(self.vocos.feature_extractor, EncodecFeatures):
            encodec_parameters = {
                "feature_extractor.encodec." + key: value
                for key, value in self.vocos.feature_extractor.encodec.state_dict().items()
            }
            self.vocos_state_dict.update(encodec_parameters)
        self.vocos.load_state_dict(self.vocos_state_dict)

        self.tokenizer = VoiceBpeTokenizer(cfg_.dataset['gpt_vocab'])
        
        self.emovec_inference_pipeline = pipeline(
            task=Tasks.emotion_recognition,
            model="iic/emotion2vec_plus_large")

        
        
    def infer(self, ref_spk_wav, ref_emt_wav):
        # process ref_spk_wav
        audio, sr = torchaudio.load(ref_spk_wav)
        if audio.shape[0] > 1:
            audio = audio[0].unsqueeze(0)
        audio = torchaudio.transforms.Resample(sr, 24000)(audio)
        cond_mel = MelSpectrogramFeatures()(audio).to(self.device)
        print(f"cond_mel shape: {cond_mel.shape}")
        auto_conditioning = cond_mel
        
        
        # get emotion vec
        cmd = 'sox {} -r 16000 emo_ref_16k.wav'.format(ref_emt_wav)
        os.system(cmd)
        rec_result = self.emovec_inference_pipeline('emo_ref_16k.wav', granularity="utterance", extract_embedding=True)
        emo_vec = rec_result[0]['feats']
        emo_vec = torch.tensor(emo_vec).unsqueeze(0).to(self.device)
        
        print(auto_conditioning.shape, emo_vec.shape)


        top_p = .8
        top_k = 30
        temperature = 0.8
        autoregressive_batch_size = 1
        length_penalty = 0.0
        num_beams = 3
        repetition_penalty = 10.0
        max_mel_tokens = 600
        sampling_rate = 24000
        with open('filelists/val.list') as f:
            lines = f.readlines()
        for sent in lines:
            wavs = []
            wavs_dvae = []
            cs = sent.strip().split('|')
            # text token
            cleand_text = cs[5]
            print(cleand_text)

            seqid = []
            for e in cleand_text.split():
                if e in label2num:
                    ids = [label2num[e]]
                else:
                    ids = self.tokenizer.encode((e))
                seqid.append(' '.join([str(x) for x in ids]))
            seqid = ' 3 '.join(seqid)
            seqid = [int(e) for e in seqid.split()]

            text_tokens = torch.IntTensor(seqid).unsqueeze(0).to(self.device)

            text_tokens = F.pad(text_tokens, (1, 0), value=0)
            text_tokens = F.pad(text_tokens, (0, 1), value=1)


            with torch.no_grad():
                codes = self.gpt.inference_speech(auto_conditioning, text_tokens, emo_vec,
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
                mel_dvae, _ = self.dvae.decode(codes)
                wav_dvae = self.vocos.decode(mel_dvae.detach().cpu())
                wav_dvae = 32767 / max(0.01, torch.max(torch.abs(wav_dvae))) * 1.0 * wav_dvae.detach()
                torch.clip(wav_dvae, -32767.0, 32767.0)
                wavs_dvae.append(wav_dvae)

                latent = self.gpt(auto_conditioning, text_tokens,
                             torch.tensor([text_tokens.shape[-1]], device=text_tokens.device), codes,
                             torch.tensor([codes.shape[-1] * self.gpt.mel_length_compression], device=text_tokens.device),
                             emo_vec,
                             cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                             return_latent=True, clip_inputs=False)
                print(latent.shape)

                wav, _ = self.bigvgan(latent, auto_conditioning.transpose(1,2))
                wav = wav.squeeze(1).cpu()

                wav = 32767 * wav 
                torch.clip(wav, -32767.0, 32767.0)
                print(wav.shape)
                #wavs.append(wav[:, :-512])
                wavs.append(wav)

                wav = torch.cat(wavs, dim=1)
                torchaudio.save('output/gpt/{}.wav'.format(cs[0]), wav.type(torch.int16), 24000)

                wav_dvae = torch.cat(wavs_dvae, dim=1)
                torchaudio.save('output/gpt/{}_dvae.wav'.format(cs[0]), wav_dvae.type(torch.int16), 24000)

        return

        
        
def get_args():
    parser = argparse.ArgumentParser(description='infer gpt')
    parser.add_argument(
        "-spk",
        "--spk",
        type=str,
        required=True,
    )

    parser.add_argument(
        "-emo",
        "--emo",
        type=str,
        required=True,
    )

    parser.add_argument(
        "-gpt",
        "--gpt_ckpt",
        type=str,
        default='exp/gpt/epoch_100.pth',
        help='gpt checkpoint file',
#         required=True,
    )

    parser.add_argument(
        "-bigvgan",
        "--bigvgan_ckpt",
        type=str,
        help="bigvgan checkpoint file",
        default='202410/bigvgan_generator.pth',
#         required=True,
    )

    args, _ = parser.parse_known_args()

    return args


if __name__ == '__main__':
    args = get_args()
    
    ref_spk_wav = args.spk
    ref_emt_wav = args.emo
    
    gpt_path = args.gpt_ckpt
    bigvgan_path = args.bigvgan_ckpt
    
    print(ref_spk_wav)
    print(ref_emt_wav)
    print(gpt_path)
    print(bigvgan_path)
    
    infer_pipe = Inference_GPT(gpt_path, bigvgan_path)
    infer_pipe.infer(ref_spk_wav, ref_emt_wav)
