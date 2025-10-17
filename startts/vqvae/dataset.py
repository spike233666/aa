import torch
import torch.utils.data
import torch.nn.functional as F

from startts.utils.utils import load_audio
from startts.vocoder.feature_extractors import MelSpectrogramFeatures


class PreprocessedMelDataset(torch.utils.data.Dataset):

    def __init__(self, cfg, audio_paths, is_eval=False):

        self.wav_paths = []
        with open(audio_paths, 'r', encoding='utf8') as fin:
            for line in fin:
                self.wav_paths.append(line.strip())

        self.pad_to = cfg['dataset']['pad_to_samples']
        self.squeeze = cfg['dataset']['squeeze']
        self.sample_rate = cfg['dataset']['sample_rate']
        self.mel_extractor = MelSpectrogramFeatures(**cfg['dataset']['mel'])
        self.is_eval = is_eval

    def __getitem__(self, index):
        try:
            wav_path = self.wav_paths[index]
            wave = load_audio(wav_path, self.sample_rate)
            #print(f"wave shape: {wave.shape}, sample_rate: {sample_rate}")
            if wave is None:
                print(f"Warning: {wav_path} loading error, skip!")
                return None

            mel = self.mel_extractor(wave)
            #print(f"mel shape: {mel.shape}")

            if mel.shape[-1] >= self.pad_to:
                start = torch.randint(0, mel.shape[-1] - self.pad_to+1, (1,))
                mel = mel[:, :, start:start+self.pad_to]
                mask = torch.zeros_like(mel)
            else:
                mask = torch.zeros_like(mel)
                padding_needed = self.pad_to - mel.shape[-1]
                mel = F.pad(mel, (0, padding_needed))
                mask = F.pad(mask, (0, padding_needed), value=1)
            assert mel.shape[-1] == self.pad_to
            if self.squeeze:
                mel = mel.squeeze()
        except:
            print(f"Warning: {wav_path} processing error, skip!")
            return None
        return mel

    def __len__(self):
        return len(self.wav_paths)


class MelCollator:

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, batch):
        batch = [x for x in batch if x is not None]
        if len(batch) == 0:
            return None
        mels = torch.stack(batch)
        return mels
