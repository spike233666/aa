import os
import augment
import json
import random
import re
import torch
import torch.nn.functional as F
import torch.utils.data
from torch import LongTensor
import librosa
import sys
#startts_root = '/speechfs02/users/liyunpei/startts/'
#if startts_root not in sys.path:
#    sys.path.append(startts_root)
import numpy as np
from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.utils.utils import load_audio, get_prompt_slice

import sentencepiece as spm
from startts.utils.utils import tokenize_by_CJK_char
from startts.egs2.emo.get_filelist import SponBehavior
from tokenizer import get_tokenizer

class GptTTSDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, datafile, is_eval=False, ratio=1.0):
        self.use_spm = False
        self.use_bpe = False
        if 'gpt_vocab' in cfg.dataset:
            self.tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])
        else:
            # self.tokenizer = spm.SentencePieceProcessor()
            # self.tokenizer.load(cfg.dataset['bpe_model'])
            self.tokenizer = get_tokenizer(multilingual = True)
            self.allowed_special = 'all'
            self.text_process = SponBehavior()
            self.use_bpe = True
            self.use_spm = True
            self.char_ratio = cfg.dataset['char_ratio'] if 'char_ratio' in cfg.dataset else 0.5
            self.pinyin_ratio_sen = cfg.dataset['pinyin_ratio_sen'] if 'pinyin_ratio_sen' in cfg.dataset else 0.2
        print(f"Using spm {self.use_spm}, bpe {self.use_bpe} tokenizer.")

        self.spk2id = {}
        with open(cfg.dataset['spk2id']) as f:
            lines = f.readlines()
            for line in lines:
                spk, id_ = line.strip().split()
                self.spk2id[spk] = int(id_)

        self.datalist = []
        self.spk2utt = {}
        with open(datafile, 'r', encoding='utf8') as fin:
            for line in fin:
                spk = line.strip().split('|')[2]
                wav_path = line.strip().split('|')[1]
                if not os.path.exists(wav_path):
                    print('{} not exists'.format(wav_path))
                    continue

                self.datalist.append(line.strip())
                if spk not in self.spk2utt:
                    self.spk2utt[spk] = [wav_path]
                else:
                    self.spk2utt[spk].append(wav_path)
        print(f'datalist has length {len(self.datalist)}')
        random.seed(12345)
        random.shuffle(self.datalist)

        # self.squeeze = cfg.dataset['squeeze']
        # self.sample_rate = cfg.dataset['sample_rate']
        self.is_eval = is_eval

        self.ratio = ratio
        self.emo_dir = cfg.dataset['emo_dir']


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

            cleand_text = f'<|{lang.lower()}|> '+cleand_text
            # print(f"cleand_text: {cleand_text}")
            seqid = self.tokenizer.encode(cleand_text, allowed_special=self.allowed_special)
            # print(f"seqid: {seqid}")
            text = LongTensor(seqid)
            # print(f"text.shape: {text} {len(text)}")

            wav_path = strs[1]
            #print("wav", wav_path)
            try:
                wav, _ = librosa.load(wav_path, sr=16000)
            except:
                print(f"Warning: {wav_path} loading error, skip!")
                return None

            if wav is None:
                print(f"Warning: {wav_path} loading error, skip!")
                return None
            wav_emo = wav


            # cond_wav_path = self.spk2prompt[strs[2]]
            spk= strs[2]
            spkutts = self.spk2utt[spk]
            cond_wav_path = random.choice(spkutts)
            #print("cond", cond_wav_path)
            try:
                cond_wav, _ = librosa.load(cond_wav_path, sr=16000)
            except:
                return None
            if cond_wav is None:
                print(f"Warning: {cond_wav_path} loading error, skip!")
                return None

            use_speed = 0
            if random.random() < 0.7:
                use_speed = 1
                factor = str(random.uniform(0.7, 1.3))
                wav = augment.EffectChain().tempo(factor).apply(torch.tensor(wav), src_info={'rate': 16000})
                wav = wav.squeeze(0).numpy()
            else:
                cond_factor = str(random.uniform(0.7, 1.3))
                wav_emo = augment.EffectChain().tempo(cond_factor).apply(torch.tensor(wav_emo), src_info={'rate': 16000})
                wav_emo = wav_emo.squeeze(0).numpy()



            cond_wave_clip = get_prompt_slice(cond_wav.reshape(1, -1), 15, 3, 16000, self.is_eval)
            cond_wave_clip = cond_wave_clip.reshape(-1)

            emo_path = '{}/{}/{}.npy'.format(self.emo_dir, spk, strs[0])
            try:
                emovec = np.load(emo_path)
            except:
                print(f"Warning: {emo_path} loading error, skip!")
                return None
            emovec = torch.tensor(emovec)

            spkid = self.spk2id[spk]

        except Exception as e:
            print(f"Warning: {wav_path} processing error, skip!")
            print(e)
            return None

        if text.shape[0] > 300 or wav.shape[0] > 28 * 16000:
            print(f"Warning: {wav_path} text len {text.shape[0]} exceed 300 or raw mel len {wav.shape[0]} exceed 2400.")
            return None

        return text, wav, cond_wave_clip, emovec, spkid, wav_emo, use_speed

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
        emovecs = []
        spkids = []
        emo_wavs = []
        use_speeds = []
        for sample in batch:
            text, wav, cond_wav, emovec, spkid, emo_wav, use_speed = sample
            text = F.pad(text, (0, max_text_len-len(text)), value=0)
            texts.append(text)

            wavs.append(wav)
            cond_wavs.append(cond_wav)
            emovecs.append(emovec)
            spkids.append(spkid)
            emo_wavs.append(emo_wav)
            use_speeds.append(use_speed)

        padded_texts = torch.stack(texts)
        emo_vec = torch.stack(emovecs)
        return {
            'padded_text': padded_texts,
            'text_lengths': LongTensor(text_lens),
            'wavs': wavs,
            'cond_wavs': cond_wavs,
            'emo_vec': emo_vec,
            'spkid': LongTensor(spkids),
            'emo_wavs': emo_wavs,
            'use_speed': LongTensor(use_speeds)
        }
