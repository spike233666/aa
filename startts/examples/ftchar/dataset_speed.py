import augment
import os
import json
import random
import torch
import torch.nn.functional as F
import torch.utils.data
from torch import LongTensor
from tqdm import tqdm

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.utils import load_audio, get_prompt_slice
import sentencepiece as spm
from startts.utils.utils import tokenize_by_CJK_char


class GptTTSDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, datafile, is_eval=False):
        self.use_spm = False
        self.use_bpe = False
        if 'gpt_vocab' in cfg.dataset:
            self.tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])
        else:
            self.tokenizer = spm.SentencePieceProcessor()
            self.tokenizer.load(cfg.dataset['bpe_model'])
            self.use_bpe = True
            self.use_spm = True
            self.char_ratio = cfg.dataset['char_ratio'] if 'char_ratio' in cfg.dataset else 0.5
            self.pinyin_ratio_sen = cfg.dataset['pinyin_ratio_sen'] if 'pinyin_ratio_sen' in cfg.dataset else 0.2
        print(f"Using spm {self.use_spm}, bpe {self.use_bpe} tokenizer.")
        self.datalist = []
        self.spk2utt = {}
        with open(datafile, 'r', encoding='utf8') as fin:
            print('---reading {}'.format(datafile))
            for line in tqdm(fin):
                self.datalist.append(line.strip())
                spk = line.strip().split('|')[2]
                wav_path = line.strip().split('|')[1]
                if spk not in self.spk2utt:
                    self.spk2utt[spk] = [wav_path]
                else:
                    self.spk2utt[spk].append(wav_path)

        random.seed(12345)
        random.shuffle(self.datalist)

        self.squeeze = cfg.dataset['squeeze']
        self.sample_rate = cfg.dataset['sample_rate']
        self.mel_extractor = MelSpectrogramFeatures(**cfg.dataset['mel'])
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
                cleand_text = tokenize_by_CJK_char(cleand_text)
                # cleand_text = f"[{strs[3]}] {cleand_text}"
                #cleand_text = cleand_text.replace(' ', '[SPACE]')
                if self.use_bpe:
                    if lang == "ZH" and random.random() > self.char_ratio:
                        chars = cleand_text.split()
                        pinyins = tokenize_by_CJK_char(strs[5]).split()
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
            wav = load_audio(wav_path, self.sample_rate)
            if wav is None:
                print(f"Warning: {wav_path} loading error, skip!")
                return None
            if random.random() < 0.8:
                factor = str(random.uniform(0.75, 1.35))
                wav = augment.EffectChain().tempo(factor).apply(wav, src_info={'rate': self.sample_rate})
            mel = self.mel_extractor(wav)[0]
            wav_length = mel.shape[1] * 256
            raw_mel = mel
            #print(f"raw_mel.shape: {raw_mel.shape}")

            spk= strs[2]
            spkutts = self.spk2utt[spk]
            cond_wav_path = random.choice(spkutts)
            cond_wav = load_audio(cond_wav_path, self.sample_rate)
            if cond_wav is None:
                print(f"Warning: {cond_wav_path} loading error, skip!")
                return None
            cond_factor = str(random.uniform(0.75, 1.35))
            cond_wav = augment.EffectChain().tempo(cond_factor).apply(cond_wav, src_info={'rate': self.sample_rate})

            cond_wave_clip = get_prompt_slice(cond_wav, 15, 3, self.sample_rate, self.is_eval)
            cond_mel = self.mel_extractor(cond_wave_clip)[0]
        except:
            print(f"Warning: {wav_path} processing error, skip!")
            return None

        if text.shape[0] > 300 or raw_mel.shape[1] > 3000:
            print(f"Warning: {wav_path} text len {text.shape[0]} exceed 300 or raw mel len {raw_mel.shape[1]} exceed 3000.")
            return None

        return text, raw_mel, cond_mel, wav_length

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
        # max_text_len = self.cfg['gpt']['max_text_tokens']

        raw_mel_lens = [x[1].shape[1] for x in batch]
        #print(raw_mel_lens)
        max_raw_mel_len = max(raw_mel_lens)
        #print(max_raw_mel_len)
        # max_qmel_len = self.cfg['gpt']['max_mel_tokens']

        cond_mel_lens = [x[2].shape[1] for x in batch]
        max_cond_mel_len = max(cond_mel_lens)

        wav_lens = [x[3] for x in batch]
        max_wav_len = max(wav_lens)

        texts = []
        raw_mels = []
        cond_mels = []
        for sample in batch:
            text, raw_mel, cond_mel, wav = sample
            text = F.pad(text, (0, max_text_len-len(text)), value=0)
            texts.append(text)
            raw_mels.append(F.pad(raw_mel, (0, max_raw_mel_len-raw_mel.shape[1]), value=0))
            cond_mels.append(F.pad(cond_mel, (0, max_cond_mel_len-cond_mel.shape[1]), value=0))

        padded_raw_mel = torch.stack(raw_mels)
        padded_cond_mel = torch.stack(cond_mels)
        padded_texts = torch.stack(texts)
        return {
            'padded_text': padded_texts,
            'text_lengths': LongTensor(text_lens),
            'padded_raw_mel': padded_raw_mel,
            'raw_mel_lengths': LongTensor(raw_mel_lens),
            'padded_cond_mel': padded_cond_mel,
            'cond_mel_lengths': LongTensor(cond_mel_lens),
            'wav_lens': LongTensor(wav_lens)
        }
