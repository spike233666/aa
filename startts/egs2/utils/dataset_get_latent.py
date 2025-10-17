import random
import re
import os
import torch
import torch.nn.functional as F
import torch.utils.data
from torch import LongTensor
import librosa
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.utils.utils import load_audio, get_prompt_slice
import sentencepiece as spm
from startts.utils.utils import tokenize_by_CJK_char
from startts.egs2.base.model_emo import UnifiedVoice

from startts.egs2.base.get_filelist import SponBehavior
from startts.utils.checkpoint import load_checkpoint

from huggingface_hub import hf_hub_download
import json5
from transformers import SeamlessM4TFeatureExtractor
import safetensors
from startts.egs2.base.maskgct_utils import build_semantic_model, build_semantic_codec, load_config



class GptTTSDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, datafile, is_eval=False, ratio=1.0):
        self.use_spm = False
        self.use_bpe = False
        if 'gpt_vocab' in cfg.dataset:
            self.tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])
        else:
            self.tokenizer = spm.SentencePieceProcessor()
            self.tokenizer.load(cfg.dataset['bpe_model'])
            self.text_process = SponBehavior()
            self.use_bpe = True
            self.use_spm = True
            self.char_ratio = cfg.dataset['char_ratio'] if 'char_ratio' in cfg.dataset else 0.5
            self.pinyin_ratio_sen = cfg.dataset['pinyin_ratio_sen'] if 'pinyin_ratio_sen' in cfg.dataset else 0.2
        print(f"Using spm {self.use_spm}, bpe {self.use_bpe} tokenizer.")


        self.datalist = []
        with open(datafile, 'r', encoding='utf8') as fin:
            for line in fin:
                self.datalist.append(line.strip())

        random.seed(12345)
        random.shuffle(self.datalist)

        self.is_eval = is_eval


    def __getitem__(self, index):
        try:
            # Fetch text and add start/stop tokens.
            line = self.datalist[index]
            # key, wav_path, spkid, language, raw_text, cleand_text
            # key, wav_path, spkid, language, raw_text
            strs = line.strip().split("|")

            lang = strs[3]
            if not self.use_spm:
                cleand_text = strs[5]
                # [language] + cleand_text
                # cleand_text = f"[{strs[3]}] {cleand_text}"
            else:
                cleand_text = strs[4]
                if cleand_text == 'None':
                    pinyin_ = self.text_process.pinyin_match(strs[5])
                    pinyins = tokenize_by_CJK_char(pinyin_).split()
                    cleand_text = " ".join(pinyins)
                else:
                    cleand_text = self.text_process.clean_pattern.sub(lambda x: self.text_process.rep_map[x.group()], cleand_text)
                    pattern = r"([!?…,.'-])([,.])"
                    repl = r"\g<1>"
                    cleand_text = re.sub(pattern, repl, cleand_text.replace('#4', ' .').replace('#1', ' ').replace('#2', ' ').replace('#3', ' ').replace('%', ' ').replace('/', ' ').replace('——', ','))

                    pattern = r"([!?…,.'-])([?!])"
                    repl = r"\g<2>"
                    cleand_text = re.sub(pattern, repl, cleand_text.replace('#4', ' .').replace('#1', ' ').replace('#2', ' ').replace('#3', ' ').replace('%', ' ').replace('/', ' ').replace('——', ','))


                    cleand_text = tokenize_by_CJK_char(cleand_text)
                    if self.use_bpe and (strs[5] != 'None'):
                        if lang == "ZH" and random.random() > self.char_ratio:
                            chars = cleand_text.split()
                            pinyin_ = self.text_process.pinyin_match(strs[5])
                            pinyins = tokenize_by_CJK_char(pinyin_).split()
                            if len(chars) == len(pinyins):
                                n = len(chars)
                                num_to_py = int(n * self.pinyin_ratio_sen)
                                indices = random.sample(range(n), num_to_py)
                                for idx in indices:
                                    chars[idx] = pinyins[idx]
                                cleand_text = " ".join(chars)

            # print(f"cleand_text: {cleand_text}")
            seqid = self.tokenizer.encode(cleand_text)
            # print(f"seqid: {seqid}")
            text = LongTensor(seqid)
            # print(f"text.shape: {text} {len(text)}")

            wav_path = strs[1]
            try:
                wav, _ = librosa.load(wav_path, sr=16000)
            except:
                return None
            if wav is None:
                print(f"Warning: {wav_path} loading error, skip!")
                return None

            wav_cond = wav
            cond_wave_clip = get_prompt_slice(wav_cond.reshape(1, -1), 15, 3, 16000, self.is_eval)
            cond_wave_clip = cond_wave_clip.reshape(-1)


        except:
            print(f"Warning: {wav_path} processing error, skip!")
            return None

        if text.shape[0] > 300 or wav.shape[0] > 26 * 16000:
            print(f"Warning: {wav_path} text len {text.shape[0]} exceed 300 or raw mel len {wav.shape[0]} exceed 2400.")
            return None

        return text, wav, cond_wave_clip

    def __len__(self):
        return len(self.datalist)


class GptTTSCollator:

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, batch):
        batch = [x for x in batch if x is not None]
        if len(batch) == 0:
            return None
        text_lens = [len(x[0]) for x in batch]
        max_text_len = max(text_lens)

        texts = []
        wavs = []
        cond_wavs = []
        for sample in batch:
            text, wav, cond_wav = sample
            text = F.pad(text, (0, max_text_len-len(text)), value=0)
            texts.append(text)

            wavs.append(wav)
            cond_wavs.append(cond_wav)

        padded_texts = torch.stack(texts)
        return {
            'padded_text': padded_texts,
            'text_lengths': LongTensor(text_lens),
            'wavs': wavs,
            'cond_wavs': cond_wavs,
        }



@torch.no_grad()
def get_emb(input_features, attention_mask):
    vq_emb = semantic_model(
        input_features=input_features,
        attention_mask=attention_mask,
        output_hidden_states=True,
    )
    feat = vq_emb.hidden_states[17]  # (B, T, C)
    feat = (feat - semantic_mean.to(feat)) / semantic_std.to(feat)
    return feat



if __name__ == "__main__":
        device = 'cuda:0'

        maskgct_cfg_path = "/speechfs03/users/siyi/Amphion/models/tts/maskgct/config/maskgct.json"
        maskgct_cfg = load_config(maskgct_cfg_path)

        extract_features = SeamlessM4TFeatureExtractor.from_pretrained(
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


        ## load gpt model ##
        cfg = OmegaConf.load('gpt.yaml')
        gpt = UnifiedVoice(**cfg.gpt)
        gpt_path = cfg.gpt_checkpoint
        load_checkpoint(gpt, gpt_path)
        gpt = gpt.to(device)
        gpt.eval()
        print(">> GPT weights restored from:", gpt_path)
        gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)


        val_dataset = GptTTSDataset(cfg, cfg.dataset['validation_files'], is_eval=False)
        val_dataloader = DataLoader(val_dataset, **cfg.dataloader_eval, collate_fn=GptTTSCollator(cfg))

        for batch_idx, batch in enumerate(val_dataloader):
            with torch.no_grad():
                inputs = extract_features(batch['wavs'], sampling_rate=16000, return_tensors="pt")
                input_features = inputs["input_features"].to(device)
                attention_mask = inputs["attention_mask"].to(device)

                inputs = extract_features(batch['cond_wavs'], sampling_rate=16000, return_tensors="pt")
                cond_input_features = inputs["input_features"].to(device)
                cond_attention_mask = inputs["attention_mask"].to(device)

                # extract_cond_emb
                cond_emb = get_emb(cond_input_features, cond_attention_mask)
                cond_mel_lengths = cond_attention_mask.sum(-1)
                # extract_semantic_code
                feat = get_emb(input_features, attention_mask)
                semantic_code, _ = semantic_codec.quantize(feat)  # (B, T)
                mel_codes_lengths = attention_mask.sum(-1)
                if feat.shape[1] > torch.max(mel_codes_lengths):
                    t = feat.shape[1] - torch.max(mel_codes_lengths)
                    feat = feat[:, :-t, :]
                    semantic_code = semantic_code[:, :-t]

                input_data = [batch['padded_text'], batch['text_lengths']]
                input_data = [d.to(device) for d in input_data]

                latent, text_lens_out, code_lens_out = gpt(cond_emb, *input_data, semantic_code, mel_codes_lengths, feat,
                        cond_mel_lengths=cond_mel_lengths,
                        emo_cond_mel_lengths=mel_codes_lengths,
                        return_latent=True,
                        clip_inputs=False,)

                latent = latent.transpose(1, 2)
                latent_list = []
                for tmp, t_len, tar_len in zip(latent, text_lens_out, mel_codes_lengths):
                    tmp = tmp[:, t_len: t_len + tar_len]
                    latent_list.append(tmp)
