import random
import torch
import torch.nn.functional as F
import torch.utils.data
from torch import LongTensor
import numpy as np

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.utils import load_audio, get_prompt_slice


label2num = {'[uv_break]':3000,
         '[laugh]':3001,
        }

emo2num = {
        "angry": 0,
        "happy": 1,
        "neutral": 2,
        "sad": 3,
        "<unk>": 4
        }

class GptTTSDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, datafile, is_eval=False, ratio=0.5):
        if 'gpt_vocab' in cfg.dataset:
            self.tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])
        self.datalist = []
        self.spk2utt = {}
        with open(datafile, 'r', encoding='utf8') as fin:
            for line in fin:
                self.datalist.append(line.strip())
                spk = line.strip().split('|')[2]
                wav_path = line.strip().split('|')[1]
                if spk not in self.spk2utt:
                    self.spk2utt[spk] = [wav_path]
                else:
                    self.spk2utt[spk].append(wav_path) 
                # key, wav_path, spkid, language, raw_text, cleand_text
        random.seed(12345)
        random.shuffle(self.datalist)

        self.squeeze = cfg.dataset['squeeze']
        self.sample_rate = cfg.dataset['sample_rate']
        self.mel_extractor = MelSpectrogramFeatures(**cfg.dataset['mel'])
        self.is_eval = is_eval

        self.ratio = ratio

        self.utt2emo = {}
        with open(datafile.replace('.list', '.label')) as f:
            lines = f.readlines()
            for line in lines:
                cs = line.strip().split('|')
                self.utt2emo[cs[0]] = emo2num[cs[-1].split('/')[-1]]


    def __getitem__(self, index):
        try:
            # Fetch text and add start/stop tokens.
            line = self.datalist[index]
            # key, wav_path, spkid, language, raw_text, cleand_text
            # key, wav_path, spkid, language, raw_text
            strs = line.strip().split("|")

            cleand_text = strs[5]
            # [language] + cleand_text
            # cleand_text = f"[{strs[3]}] {cleand_text}"

            # print(f"cleand_text: {cleand_text}")
            # seqid = self.tokenizer.encode(cleand_text)
            seqid = []
            for e in cleand_text.split():
                if e in label2num:
                    ids = [label2num[e]]
                else:
                    ids = self.tokenizer.encode((e))
                seqid.append(' '.join([str(x) for x in ids]))
            seqid = ' 3 '.join(seqid)
            seqid = [int(e) for e in seqid.split()]

            # print(f"seqid: {seqid}")
            text = LongTensor(seqid)
            # print(f"text.shape: {text} {len(text)}")

            wav_path = strs[1]
            wav = load_audio(wav_path, self.sample_rate)
            if wav is None:
                print(f"Warning: {wav_path} loading error, skip!")
                return None
            mel = self.mel_extractor(wav)[0]
            wav_length = mel.shape[1] * 256
            raw_mel = mel
            #print(f"raw_mel.shape: {raw_mel.shape}")

            spk= strs[2]
            if random.random() < self.ratio:
                print('!!!!!!!!!!!! wav_cond != wav')
                spkutts = self.spk2utt[spk]
                wav_path_cond = random.choice(spkutts)
                wav_cond = load_audio(wav_path_cond, self.sample_rate)
                if wav_cond is None:
                    print(f"Warning: {wav_path_cond} loading error, skip!")
                    return None
            else:
                wav_cond = wav

            cond_wave_clip = get_prompt_slice(wav_cond, 15, 3, self.sample_rate, self.is_eval)
            cond_mel = self.mel_extractor(cond_wave_clip)[0]

            emo_path = '/speechfs01/users/siyi/emovecs/utterance/{}/{}.npy'.format(spk, strs[0])
            emovec = np.load(emo_path)
            emovec = torch.tensor(emovec)

            emo_id = self.utt2emo[strs[0]]
        except:
            print(f"Warning: {wav_path} processing error, skip!")
            return None

        if text.shape[0] > 300 or raw_mel.shape[1] > 2400:
            print(f"Warning: {wav_path} text len {text.shape[0]} exceed 300 or raw mel len {raw_mel.shape[1]} exceed 2400.")
            return None

        return text, raw_mel, cond_mel, wav_length, emovec, emo_id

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
        emovecs = []
        emoids = []
        for sample in batch:
            text, raw_mel, cond_mel, wav, emovec, emo_id = sample
            text = F.pad(text, (0, max_text_len-len(text)), value=0)
            texts.append(text)
            raw_mels.append(F.pad(raw_mel, (0, max_raw_mel_len-raw_mel.shape[1]), value=0))
            cond_mels.append(F.pad(cond_mel, (0, max_cond_mel_len-cond_mel.shape[1]), value=0))
            emovecs.append(emovec)
            emoids.append(emo_id)

        padded_raw_mel = torch.stack(raw_mels)
        padded_cond_mel = torch.stack(cond_mels)
        padded_texts = torch.stack(texts)
        emo_vec = torch.stack(emovecs)
        return {
            'padded_text': padded_texts,
            'text_lengths': LongTensor(text_lens),
            'padded_raw_mel': padded_raw_mel,
            'raw_mel_lengths': LongTensor(raw_mel_lens),
            'padded_cond_mel': padded_cond_mel,
            'cond_mel_lengths': LongTensor(cond_mel_lens),
            'wav_lens': LongTensor(wav_lens),
            'emo_vec': emo_vec,
            'emo_id': LongTensor(emoids),
        }
