import os
import random
import torch
import torch.nn.functional as F
import torch.utils.data
from torch import LongTensor
from tqdm import tqdm
from collections import defaultdict
import torchaudio

from audio import load_audio, get_prompt_slice


class HifiGANDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, datafile, is_eval=False):
        self.datalist = []
        with open(datafile, 'r', encoding='utf8') as fin:
            for line in fin:
                self.datalist.append(line.strip())
                # strs = line.strip().split("|")

        self.squeeze = cfg.dataset['squeeze']
        self.sample_rate = cfg.dataset['sample_rate']
        self.is_eval = is_eval

        self.segment_size = 8192 # 12288 # 24576
        self.hop_length = 1024
        self.chunk = self.segment_size // self.hop_length

    def __getitem__(self, index):
        # try:
        if 1:
            line = self.datalist[index]
            strs = line.strip().split("|")

            wav_path = strs[1]

            wav = load_audio(wav_path, self.sample_rate)
            if wav is None:
                print(f"Warning: {wav_path} loading error, skip!")
                return None
            audio_24k = wav # torchaudio.functional.resample(wav, self.sample_rate, 24000)
            audio_24k = audio_24k[: , : 3*24000]

            latent_path = '/speechfs01/users/siyi/startts/startts/gen_latent/latents/' + wav_path
            latent_path = latent_path.replace('.flac', '.pt').replace('.wav', '.pt')
            try:
                gpt_latent = torch.load(latent_path)
            except:
                print(f"Warning: {wav_path} load gpt latent error, skip!")
                return None

            gpt_latent = gpt_latent[:, :-2, :]
            assert gpt_latent.size(1) * 1024 < wav.size(1)
            wav = wav[:, :gpt_latent.size(1) * 1024]

            start = 0
            if gpt_latent.size(1) > self.chunk:
                start = random.randint(0, gpt_latent.size(1) - self.chunk)
            end = min(start + self.chunk, gpt_latent.size(1))

            gpt_latent = gpt_latent[:, start:end, :]
            wav = wav[:, start * self.hop_length : end *self.hop_length]
            wav_length = gpt_latent.size(1) * 1024

        # except:
        #     print(f"Warning: {wav_path} processing error, skip!")
        #     return None

        return gpt_latent.squeeze(0).transpose(0,1), wav_length, wav, audio_24k

    def __len__(self):
        return len(self.datalist)


class HifiGANCollator:
    def __init__(self):
        pass

    def __call__(self, batch):
        batch = [x for x in batch if x is not None]
        if len(batch) == 0:
            return None


        gpt_latent_lens = [x[0].shape[1] for x in batch]
        max_gpt_latent_len = max(gpt_latent_lens)

        wav_lens = [x[1] for x in batch]
        max_wav_len = max(wav_lens)

        audio_24k_sub1 = []
        audio_24k_sub2 = []
        wav24k_lens_sub1 = []
        wav24k_lens_sub2 = []

        latents = []
        wav_padded = []
        wav24k_padded = []
        # This is the sequential "background" tokens that are used as padding for text tokens, as specified in the DALLE paper.
        for sample in batch:
            gpt_latent, wav_len, wav, audio_24k = sample
            tmp_latent = F.pad(gpt_latent.squeeze(0), (0, max_gpt_latent_len - gpt_latent.shape[1]), value=0 )
            latents.append(tmp_latent)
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

        padded_latents = torch.stack(latents)
        padded_wav = torch.stack(wav_padded)
        padded_wav24k = torch.stack(wav24k_padded)

        wav24k_lens = torch.LongTensor(wav24k_lens)

        return {
            'wav_lens': LongTensor(wav_lens),
            'padded_wav': padded_wav.squeeze(1),
            'padded_latents': padded_latents.transpose(1,2),
            'gpt_latent_lens': LongTensor(gpt_latent_lens),
            'padded_wav24k': padded_wav24k,
            'wav24k_lens': wav24k_lens,
        }
