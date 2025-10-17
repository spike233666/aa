import torchaudio
import os
import re
import torch
import torch.nn.functional as F
import sentencepiece as spm

import json
import numpy as np
import argparse
from omegaconf import OmegaConf
from model_speed import UnifiedVoice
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

from startts.egs2.emo.get_filelist import SponBehavior


class Inference_GPT:
    def __init__(self, gpt_path):
        model_dir = '202502'
        config = '202502/config.yaml'
        device = 'cuda:0'
        self.device = device
        
        cfg = OmegaConf.load(config)
        
        
        ## load tokenizer ##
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
        self.tokenizer = tokenizer


        ## load gpt model ##
        cfg_ = OmegaConf.load('config_gpt.yaml')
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
        safetensors.torch.load_model(codec_encoder, codec_encoder_ckpt)
        safetensors.torch.load_model(codec_decoder, codec_decoder_ckpt)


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
        
        
    def infer(self, spk_cond_audio, emo_cond_audio):
        
        ## spk prompt ##
        audio, _ = librosa.load(spk_cond_audio, sr=16000)
        inputs = self.extract_features(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs["input_features"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        cond_emb = self.maskgct_pipline.get_emb(input_features, attention_mask)
        auto_conditioning = cond_emb
        cond_scode = self.maskgct_pipline.get_scode(cond_emb)


        ## emo prompt ##
        audio, _ = librosa.load(emo_cond_audio, sr=16000)
        inputs = self.extract_features(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs["input_features"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        emo_cond_emb = self.maskgct_pipline.get_emb(input_features, attention_mask)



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
        with open('filelists/val.list') as f:
            lines = f.readlines()

        fr = []
        for sent in lines[:5]:
            wavs = []
            cs = sent.strip().split('|')
            text = self.text_process.clean_pattern.sub(lambda x: self.text_process.rep_map[x.group()], cs[4])

            pattern = r"([!?…,.'-])([,.])"
            repl = r"\g<1>"
            text = re.sub(pattern, repl, text.replace('#4', '.').replace('#1', ' ').replace('#2', ' ').replace('#3', ' ').replace('%', ' ').replace('/', ' ').replace('——', ','))

            print(text)
            cleand_text = tokenize_by_CJK_char(text)
            print(cleand_text)
            text_tokens = torch.IntTensor(self.tokenizer.encode(cleand_text)).unsqueeze(0).to(self.device)

            # text_tokens = F.pad(text_tokens, (0, 1))  # This may not be necessary.
            # text_tokens = F.pad(text_tokens, (1, 0), value=0)
            text_tokens = F.pad(text_tokens, (0, 1), value=1)
            text_tokens = text_tokens.to(self.device)
            # print(text_tokens)
            # print(text_tokens.shape)

            wav_path = cs[1]
            tmp, sr_ = librosa.load(wav_path)
            gt_num = int(tmp.shape[0] / sr_ * 50)
            gt_low = int(gt_num * 0.5)
            gt_up =  int(gt_num * 1.5)

            with torch.no_grad():
                for alpha in [0.0, 0.4, 0.8, 1.0, 1.2, 1.4]:
                    for num_token_tar in range(gt_low, gt_up, 20):
                        emovec = self.gpt.merge_emovec(
                                auto_conditioning,
                                emo_cond_emb,
                                torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                                alpha
                                )
                        codes = self.gpt.inference_speech(auto_conditioning, text_tokens, emo_cond_emb,
                                                    cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                                                    emo_cond_mel_lengths=torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                                                    emo_vec = emovec,
                                                    use_speed=True,
                                                    num_codes=torch.tensor([num_token_tar], device=text_tokens.device),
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
                        code_lens = []
                        for code in codes:
                            if 8193 not in code:
                                code_lens.append(len(code))
                                code_lens = len(code)
                            else:
                                len_ = (code == 8193).nonzero(as_tuple=False)[0]+1
                                code_lens = len_-1
                        codes = codes[:, :code_lens] 
                        print(codes)
                        num_token_infer = codes.shape[-1]

                        fr.append(abs(num_token_infer - num_token_tar) / num_token_tar)

                        vq = self.maskgct_pipline.semantic_codec.quantizer.vq2emb(codes.unsqueeze(1))
                        torch.save(vq.cpu(), 'output/gpt_speed/{}_{}_{}_{}_vq.pt'.format(cs[0], str(alpha), str(num_token_tar).zfill(3), str(num_token_infer).zfill(3)))

                        scode_infer = codes
                        combine_semantic_code = torch.cat([cond_scode, scode_infer], dim=-1)
                        recovered_audio = self.maskgct_pipline.s2a_inference(
                            prompt_speech_path=spk_cond_audio,
                            combine_semantic_code=combine_semantic_code
                            )
                        sf.write('output/gpt_speed/{}_{}_{}_{}.wav'.format(cs[0], str(alpha), str(num_token_tar).zfill(3), str(num_token_infer).zfill(3)), recovered_audio[:-480], 24000)

                        latent, text_lens_out, code_lens_out = self.gpt(auto_conditioning, text_tokens,
                            torch.tensor([text_tokens.shape[-1]], device=text_tokens.device),
                            codes,
                            torch.tensor([codes.shape[-1]], device=text_tokens.device),
                            emo_cond_emb,
                            cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                            emo_cond_mel_lengths=torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                            emo_vec=emovec,
                            use_speed=torch.ones(text_tokens.size(0)).to(text_tokens.device).long(),
                            return_latent=True, clip_inputs=False)
                        latent = latent.transpose(1, 2)

                        latent_list = []
                        for tmp, t_len, tar_len in zip(latent, text_lens_out, torch.tensor([codes.shape[-1]], device=text_tokens.device)):
                            tmp = tmp[:, t_len: t_len + tar_len]
                            latent_list.append(tmp)
                        torch.save(latent_list[0].cpu(), 'output/gpt_speed/{}_{}_{}_{}_latent.pt'.format(cs[0], str(alpha), str(num_token_tar).zfill(3), str(num_token_infer).zfill(3)))


        return

                
def get_args():
    parser = argparse.ArgumentParser(description='infer gpt')
    parser.add_argument(
        "-spk",
        "--spk",
        type=str,
        default='/speechfs01/users/siyi/data/senqiroles/24k/NanHuangLongYiDou/speak/ZH/wav/01_000011.wav',
        # default='/speechfs01/users/siyi/data/senqiroles/24k/NvJiuTiaoShaLuo/speak/ZH/wav/01_000070.wav',
    )

    parser.add_argument(
        "-emo",
        "--emo",
        type=str,
        default='emoref/g-sad.wav',
    )

    parser.add_argument(
        "-gpt",
        "--gpt_ckpt",
        type=str,
        default='exp/gpt_speed//checkpoint_11500.pth',
        help='gpt checkpoint file',
    )

    args, _ = parser.parse_known_args()

    return args


if __name__ == '__main__':
    args = get_args()

    ref_spk_wav = args.spk
    ref_emt_wav = args.emo

    gpt_path = args.gpt_ckpt

    print(ref_spk_wav)
    print(ref_emt_wav)
    print(gpt_path)

    infer_pipe = Inference_GPT(gpt_path)
    infer_pipe.infer(ref_spk_wav, ref_emt_wav)
