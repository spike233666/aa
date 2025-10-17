import augment
import torch
import torch.nn.functional as F
import librosa
import numpy as np
import random
import os
import re
from torch.utils.data import DataLoader
from modules.audio import mel_spectrogram

import sentencepiece as spm
from startts.utils.utils import tokenize_by_CJK_char
from startts.egs2.emo.get_filelist import SponBehavior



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
        self.data = self.emo_data * 60
        print('情感数据重复60倍，共{}条'.format(len(self.data)))

        with open('/speechfs03/users/siyi/online/startts/startts/egs2/basespeedv1/filelists/train.list', 'r') as f:
            lines = f.readlines()
            for line in lines:
                self.data.append(line.strip())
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


        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load('../base/202502/bpe.model')
        self.text_process = SponBehavior()


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        idx = idx % len(self.data)
        line = self.data[idx]
        strs = line.strip().split("|")

        wav_path = strs[1].replace('开拓者\(女\)', '开拓者(女)').replace('开拓者\(男\)', '开拓者(男)').replace('\ ', ' ')

        ## 文本 ##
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

        seqid = self.tokenizer.encode(cleand_text)
        text = torch.LongTensor(seqid)

        if text.shape[0] > 250:
            print(f"The text of audio {wav_path} is too long, skipping")
            return self.__getitem__(random.randint(0, len(self)))


        ## 拼接 ##
        spk= strs[2]
        if (spk in self.spks):
            spkutts = self.spk2utt[spk]
            utt_ref = random.choice(spkutts)
            wav_ref_path = self.utt2wav[utt_ref]

            try:
                speech_ref, orig_sr = librosa.load(wav_ref_path, sr=self.sr)
                speech_ref = speech_ref[:8*orig_sr]

                speech_infer, orig_sr_infer = librosa.load(wav_path, sr=self.sr)
                speech_infer = speech_infer[:int(16*orig_sr_infer - speech_ref.shape[0])]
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
            flag = 1

        else:

            try:
                speech, orig_sr = librosa.load(wav_path, sr=self.sr)
                speech = speech[:16*orig_sr]
            except Exception as e:
                print(f"Failed to load wav file with error {e}")
                return self.__getitem__(random.randint(0, len(self)))

            if len(speech) < self.sr * duration_setting["min"] or len(speech) > self.sr * duration_setting["max"]:
                print(f"Audio {wav_path} is too short or too long, skipping")
                return self.__getitem__(random.randint(0, len(self)))

            if orig_sr != self.sr:
                speech = librosa.resample(speech, orig_sr, self.sr)

            seg_wavlen = int(speech.shape[0] * random.uniform(0.2, 0.8))
            speech_infer = speech[:seg_wavlen]
            speech_ref = speech[seg_wavlen:]
            flag = 0
            if random.uniform(0, 1) < 0.2:
                flag = 1


        # gpt_wav = librosa.resample(speech_infer, orig_sr = self.sr, target_sr=16000)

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
        '''
        emovec_path_infer = '{}/{}/{}.npy'.format(self.emo_dir, spk, strs[0])
        try:
            emovec_infer = np.load(emovec_path_infer)
        except:
            print(f"Warning: {emovec_path_infer} loading error, skip!")
            return None
        emovec_infer = torch.tensor(emovec_infer)
        '''
        emovec_infer = torch.zeros(1024)


        # 对目标音频进行变速
        # if flag == 1 and random.random() < 0.4:
        if random.random() < 0.4:
            factor = str(random.uniform(0.8, 1.35))
            speech_infer = augment.EffectChain().tempo(factor).apply(torch.tensor(speech_infer), src_info={'rate': self.sr})
            speech_infer = speech_infer.squeeze(0).numpy()

            wave_infer = torch.from_numpy(speech_infer).float().unsqueeze(0)
            infer_wavlen = wave_infer.size(1)

        gpt_wav = librosa.resample(speech_infer, orig_sr = self.sr, target_sr=16000)

        return wave_infer.squeeze(0), mel_infer, wave_ref.squeeze(0), mel_ref, prompt_len, prompt_wavlen, infer_len, infer_wavlen, flag, emovec_infer, gpt_wav, text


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

    text_lens = [len(b[11]) for b in batch]
    max_text_len = max(text_lens)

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
    gpt_wavs = []
    texts = []

    for bid, (wave, mel, wav_ref, mel_ref, prompt_len, prompt_wavlen, infer_len, infer_wavlen, _, emovec, gpt_wav, text) in enumerate(batch):
        mels[bid, :, :infer_len] = mel
        waves[bid, : infer_wavlen] = wave

        ref_mels[bid, :, :prompt_len] = mel_ref
        ref_waves[bid, : prompt_wavlen] = wav_ref

        emovecs[bid, :] = emovec

        gpt_wavs.append(gpt_wav)
        text = F.pad(text, (0, max_text_len-len(text)), value=0)
        texts.append(text)
    padded_texts = torch.stack(texts)

    return waves, mels, ref_waves, ref_mels, infer_wavlens, infer_lens, prompt_lens, prompt_wavlens, flags, emovecs, padded_texts, torch.tensor(text_lens).long(), gpt_wavs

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
