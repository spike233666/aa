import torch
import librosa
import numpy as np
import random
import os
from torch.utils.data import DataLoader
from modules.audio import mel_spectrogram


duration_setting = {
    "min": 0.5,
    "max": 16.0,
}
# assume single speaker
def to_mel_fn(wave, mel_fn_args):
    return mel_spectrogram(wave, **mel_fn_args)

class FT_Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        data_path,
        spect_params,
        sr=22050,
        batch_size=1,
    ):

        self.spks = []
        self.emo_data = []
        self.spk2utt = {}
        self.utt2wav = {}
        with open('/speechfs02/users/siyi/data/processed/emo/train_emo.list', 'r') as f:
            lines = f.readlines()
            for line in lines:
                cs = line.strip().split('|')
                spk = cs[2]
                wav_path = cs[1]
                utt = cs[0]

                if not os.path.exists(wav_path):
                    print('{} not exists'.format(wav_path))
                    continue
                self.emo_data.append(line.strip())

                self.utt2wav[utt] = wav_path
                if spk not in self.spks:
                    self.spks.append(spk)

                if spk not in self.spk2utt:
                    self.spk2utt[spk] = [utt]
                else:
                    self.spk2utt[spk].append(utt)
        self.data = self.emo_data 
        print('共{}条训练数据'.format(len(self.data)))

        self.emo_dir = '/speechfs03/users/siyi/store/emovecs/utterance'
        random.seed(12345)
        random.shuffle(self.data)


        self.sr = sr
        self.mel_fn_args = {
            "n_fft": spect_params['n_fft'],
            "win_size": spect_params['win_length'],
            "hop_size": spect_params['hop_length'],
            "num_mels": spect_params['n_mels'],
            "sampling_rate": sr,
            "fmin": spect_params['fmin'],
            "fmax": None if spect_params['fmax'] == "None" else spect_params['fmax'],
            "center": False
        }

        assert len(self.data) != 0
        while len(self.data) < batch_size:
            self.data += self.data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        idx = idx % len(self.data)
        line = self.data[idx]
        strs = line.strip().split("|")

        wav_path = strs[1]
        spk= strs[2]
        if 1:
            spkutts = self.spk2utt[spk]
            utt_ref = random.choice(spkutts)
            wav_ref_path = self.utt2wav[utt_ref]

            try:
                speech_ref, orig_sr = librosa.load(wav_ref_path, sr=self.sr)
                speech_ref = speech_ref[:8*orig_sr]

                speech_infer, orig_sr_infer = librosa.load(wav_path, sr=self.sr)
                speech_infer = speech_infer[:8*orig_sr_infer]
            except Exception as e:
                print(f"Failed to load wav file with error {e}")
                return self.__getitem__(random.randint(0, len(self)))

            if len(speech_infer) < self.sr * duration_setting["min"] or len(speech_infer) > self.sr * duration_setting["max"]:
                print(f"Audio {wav_path} is too short or too long, skipping")
                return self.__getitem__(random.randint(0, len(self)))

            if orig_sr != self.sr:
                speech_ref = librosa.resample(speech_ref, orig_sr, self.sr)
            if orig_sr_infer != self.sr:
                speech_infer = librosa.resample(speech_infer, orig_sr_infer, self.sr)

            # 参考音频的info
            wave_ref = torch.from_numpy(speech_ref).float().unsqueeze(0)
            mel_ref = to_mel_fn(wave_ref, self.mel_fn_args).squeeze(0)
            prompt_len = mel_ref.size(1)
            prompt_wavlen = wave_ref.size(1)


            # 目标音频的info
            wave_infer = torch.from_numpy(speech_infer).float().unsqueeze(0)
            mel_infer = to_mel_fn(wave_infer, self.mel_fn_args).squeeze(0)
            infer_len = mel_infer.size(1)
            infer_wavlen = wave_infer.size(1)

            # 目标音频的emovec
            emovec_path_infer = '{}/{}/{}.npy'.format(self.emo_dir, spk, strs[0])
            try:
                emovec_infer = np.load(emovec_path_infer)
            except:
                print(f"Warning: {emovec_path_infer} loading error, skip!")
                return None
            emovec_infer = torch.tensor(emovec_infer)

            flag = 1

        return wave_infer.squeeze(0), mel_infer, wave_ref.squeeze(0), mel_ref, prompt_len, prompt_wavlen, infer_len, infer_wavlen, flag, emovec_infer


def build_ft_dataloader(data_path, spect_params, sr, batch_size=1, num_workers=0):
    dataset = FT_Dataset(data_path, spect_params, sr, batch_size)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate,
        prefetch_factor=4
    )
    return dataloader

def collate(batch):
    batch_size = len(batch)

    # sort by mel length
    lengths = [b[1].shape[1] for b in batch]
    batch_indexes = np.argsort(lengths)[::-1]
    batch = [batch[bid] for bid in batch_indexes]

    nmels = batch[0][1].size(0)

    prompt_lens = [b[4] for b in batch]
    prompt_wavlens = [b[5] for b in batch]
    infer_lens = [b[6] for b in batch]
    infer_wavlens = [b[7] for b in batch]
    flags = [b[8] for b in batch]
    max_mel_length = max(infer_lens)
    max_wave_length = max(infer_wavlens)
    max_refmel_length = max(prompt_lens)
    max_refwave_length = max(prompt_wavlens)

    mels = torch.zeros((batch_size, nmels, max_mel_length)).float() - 10
    waves = torch.zeros((batch_size, max_wave_length)).float()
    ref_mels = torch.zeros((batch_size, nmels, max_refmel_length)).float() - 10
    ref_waves = torch.zeros((batch_size, max_refwave_length)).float()
    emovecs = torch.zeros((batch_size, 1024)).float()

    prompt_lens = torch.tensor(prompt_lens).long()
    prompt_wavlens = torch.tensor(prompt_wavlens).long()
    infer_lens = torch.tensor(infer_lens).long()
    infer_wavlens = torch.tensor(infer_wavlens).long()
    flags = torch.tensor(flags).long()

    for bid, (wave, mel, wav_ref, mel_ref, prompt_len, prompt_wavlen, infer_len, infer_wavlen, _, emovec) in enumerate(batch):
        mels[bid, :, :infer_len] = mel
        waves[bid, : infer_wavlen] = wave

        ref_mels[bid, :, :prompt_len] = mel_ref
        ref_waves[bid, : prompt_wavlen] = wav_ref

        emovecs[bid, :] = emovec

    return waves, mels, ref_waves, ref_mels, infer_wavlens, infer_lens, prompt_lens, prompt_wavlens, flags, emovecs

if __name__ == "__main__":
    data_path = "./example/reference"
    sr = 22050
    spect_params = {
        "n_fft": 1024,
        "win_length": 1024,
        "hop_length": 256,
        "n_mels": 80,
        "fmin": 0,
        "fmax": 8000,
    }
    dataloader = build_ft_dataloader(data_path, spect_params, sr, batch_size=2, num_workers=0)
    for idx, batch in enumerate(dataloader):
        wave, mel, wave_lengths, mel_lengths = batch
        print(wave.shape, mel.shape)
        if idx == 10:
            break
