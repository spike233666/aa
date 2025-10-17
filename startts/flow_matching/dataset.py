import os
import random
import torch
import torch.nn.functional as F
import torch.utils.data
from torch import LongTensor
from tqdm import tqdm
from collections import defaultdict

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.utils import load_audio, get_prompt_slice


class FlowMatchingDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, datafile, is_eval=False):
        super().__init__()
        if 'gpt_vocab' in cfg.dataset:
            self.tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])
        self.datalist = []
        with open(datafile, 'r', encoding='utf8') as fin:
            for line in fin:
                self.datalist.append(line.strip())
                # key, wav_path, spkid, language, raw_text, cleand_text
                strs = line.strip().split("|")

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

            key = strs[0]
            wav_path = strs[1]

            wav = load_audio(wav_path, self.sample_rate)
            if wav is None:
                print(f"Warning: {wav_path} loading error, skip!")
                return None
            mel_raw = self.mel_extractor(wav)[0]
            # print(f"mel_raw.shape: {mel_raw.shape}")

            mel_refer = get_prompt_slice(mel_raw, 400, 100, 1, self.is_eval)
            if mel_refer.shape[1] > 300:
                mel_refer = mel_refer[:, :300]

            if mel_raw.shape[1] > 400:
                mel_raw = mel_raw[:, :400]
            wav_length = mel_raw.shape[1] * 256
        except:
            print(f"Warning: {wav_path} processing error, skip!")
            return None

        return key, mel_raw, mel_refer, wav_length, mel_raw.shape[1], mel_refer.shape[1]

    def __len__(self):
        return len(self.datalist)


class FlowMatchingCollator:
    def __init__(self):
        pass

    def __call__(self, batch):
        batch = [x for x in batch if x is not None]
        if len(batch) == 0:
            return None

        mel_lens = [x[1].shape[1] for x in batch]
        max_mel_len = max(mel_lens)

        mel_refer_lens = [x[2].shape[1] for x in batch]
        max_mel_refer_len = max(mel_refer_lens)

        wav_lens = [x[3] for x in batch]
        max_wav_len = max(wav_lens)

        mels = []
        mel_lengths = []
        mel_refers = []
        mel_refer_lengths = []
        # This is the sequential "background" tokens that are used as padding for text tokens, as specified in the DALLE paper.
        for sample in batch:
            key, mel, mel_refer, wav_len, mel_len, mel_refer_len = sample
            mels.append(F.pad(mel, (0, max_mel_len-mel.shape[1]), value=0))
            mel_refers.append(F.pad(mel_refer, (0, max_mel_refer_len-mel_refer.shape[1]), value=0))
            mel_lengths.append(mel_len)
            mel_refer_lengths.append(mel_refer_len)


        padded_mel = torch.stack(mels)
        padded_mel_refer = torch.stack(mel_refers)
        return {
            'padded_mel': padded_mel,
            'padded_mel_lengths': LongTensor(mel_lens),
            'padded_mel_refer': padded_mel_refer,
            'padded_mel_refer_lengths': LongTensor(mel_refer_lens),
            'wav_lens': LongTensor(wav_lens)
        }


