import os
from omegaconf import OmegaConf
import random
import torch
import torch.nn.functional as F
import torch.utils.data
from torch import LongTensor
from tqdm import tqdm
from collections import defaultdict
import torchaudio

from audio import load_audio, get_prompt_slice
from noise import augment_audio
from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.vocoder.feature_extractors import MelSpectrogramFeatures


cfg = OmegaConf.load('gpt.yaml')

class HifiGANDataset(torch.utils.data.Dataset):
    def __init__(self, sr, datafile, is_eval=False):
        self.datalist = []
        with open(datafile, 'r', encoding='utf8') as fin:
            for line in fin:
                self.datalist.append(line.strip())
                # strs = line.strip().split("|")

        self.sample_rate = sr
        self.is_eval = is_eval

        # self.segment_size = 8192 # 12288 # 24576
        # self.hop_length = 1024
        # self.chunk = self.segment_size // self.hop_length

        self.tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])
        self.mel_extractor = MelSpectrogramFeatures(**cfg.dataset['mel'])

    def __getitem__(self, index):
        try:
            line = self.datalist[index]
            strs = line.strip().split("|")

            wav_path = strs[1]

            wav = load_audio(wav_path, self.sample_rate)
            wav = wav[:, : 4*24000]
            if wav is None:
                print(f"Warning: {wav_path} loading error, skip!")
                return None
            audio_24k = wav # torchaudio.functional.resample(wav, self.sample_rate, 24000)
            audio_24k = audio_24k[: , : 3*24000]

            cleand_text = strs[5]
            seqid = self.tokenizer.encode(cleand_text)
            text_tokens = torch.LongTensor(seqid)

            wav_length = wav.size(1)

            audio_data = wav[0].numpy()
            noisy_audio = augment_audio(audio_data, self.sample_rate)
            noisy_audio = torch.FloatTensor(noisy_audio).unsqueeze(0)

            mel = self.mel_extractor(noisy_audio)[0]

        except:
            print(f"Warning: {wav_path} processing error, skip!")
            return None

        return text_tokens, wav, wav_length, audio_24k, mel

    def __len__(self):
        return len(self.datalist)


class HifiGANCollator:
    def __init__(self):
        pass

    def __call__(self, batch):
        batch = [x for x in batch if x is not None]
        if len(batch) == 0:
            return None

        text_lens = [x[0].size(0) for x in batch]
        max_text_len = max(text_lens)

        wav_lens = [x[2] for x in batch]
        max_wav_len = max(wav_lens)

        mel_lens = [x[4].shape[1] for x in batch]
        max_mel_len = max(mel_lens)

        audio_24k_sub1 = []
        audio_24k_sub2 = []
        wav24k_lens_sub1 = []
        wav24k_lens_sub2 = []

        texts = []
        wav_padded = []
        wav24k_padded = []
        mels = []
        # This is the sequential "background" tokens that are used as padding for text tokens, as specified in the DALLE paper.
        for sample in batch:
            text_token, wav, wav_len, audio_24k, mel = sample

            texts.append(F.pad(text_token, (0, max_text_len-len(text_token)), value=1))
            mels.append(F.pad(mel, (0, max_mel_len-mel.shape[1]), value=0))

            if wav.shape[1] < max_wav_len:
                wav_padded.append(F.pad(wav, (0, max_wav_len - wav.shape[1]), value=0))
            else:
                wav_padded.append(wav[:, :max_wav_len])


            mid = random.randint(int(audio_24k.size(1) * 0.2), int(audio_24k.size(1) * 0.8)) 

            audio_24k_sub1.append(audio_24k[:, :mid])
            wav24k_lens_sub1.append(mid)

            audio_24k_sub2.append(audio_24k[:, mid:])
            wav24k_lens_sub2.append(audio_24k.size(1) - mid)

        wav24k_lens = wav24k_lens_sub1 + wav24k_lens_sub2
        max_wav24k_len = max(wav24k_lens)
        for audio_24k in audio_24k_sub1 + audio_24k_sub2:
            wav24k_padded.append(F.pad(audio_24k, (0, max_wav24k_len - audio_24k.shape[1]), value=0) )

        padded_text = torch.stack(texts)
        padded_wav = torch.stack(wav_padded)
        padded_wav24k = torch.stack(wav24k_padded)
        padded_mel = torch.stack(mels)
        wav24k_lens = torch.LongTensor(wav24k_lens)

        return {
            'padded_text': padded_text,
            'text_lengths': LongTensor(text_lens),
            'padded_mel': padded_mel,
            'mel_lengths': LongTensor(mel_lens),
            'wav_lens': LongTensor(wav_lens),
            'padded_wav': padded_wav.squeeze(1),
            'padded_wav24k': padded_wav24k,
            'wav24k_lens': wav24k_lens,
        }
