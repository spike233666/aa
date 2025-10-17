import random
import torch
import torch.nn.functional as F
import torch.utils.data
from torch import LongTensor

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.utils import load_audio, get_prompt_slice


label_1 = ['TEXT', 'STUR', 'REP', 'PAU', 'PROL', 'REAL', 'DOUT', 'SUR', 'COQU', 'LAGH', 'SNOR', 'CRY']
label_2 = ['SIGH', 'TSK', 'OTH', 'LAGHCACH', 'LAGHAWK', 'LAGHSCOF', 'LAGHINVL']
label_3 = ['SPACE']
tag2id = {e:ind for ind, e in enumerate(label_1 + label_2 + label_3)}

class GptTTSDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, datafile, is_eval=False):
        if 'gpt_vocab' in cfg.dataset:
            self.tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])
        self.datalist = []
        with open(datafile, 'r', encoding='utf8') as fin:
            for line in fin:
                self.datalist.append(line.strip())
                # key, wav_path, spkid, language, raw_text, cleand_text
        random.seed(12345)
        random.shuffle(self.datalist)

        self.squeeze = cfg.dataset['squeeze']
        self.sample_rate = cfg.dataset['sample_rate']
        self.mel_extractor = MelSpectrogramFeatures(**cfg.dataset['mel'])
        self.is_eval = is_eval

        # self.label_1 = ['TEXT', 'STUR', 'REP', 'PAU', 'PROL', 'REAL', 'DOUT', 'SUR', 'COQU', 'LAGH', 'SNOR']
        # self.label_2 = ['SIGH', 'TSK', 'OTH', 'LAGHCACH', 'LAGHAWK', 'LAGHSCOF', 'LAGHINVL']
        # self.label_3 = ['SPACE']
        # self.tag2id = {e:ind for ind, e in enumerate(self.label_1 + self.label_2 + self.label_3)}
        self.tag2id = {e:ind for ind, e in enumerate(label_1 + label_2 + label_3)}

        with open('spk2id') as f:
            lines = f.readlines()
            self.spk2id = {}
            for line in lines:
                name, id_ = line.strip().split()
                self.spk2id[name] = int(id_)


    def __getitem__(self, index):
        try:
            # Fetch text and add start/stop tokens.
            line = self.datalist[index]
            # key, wav_path, spkid, language, raw_text, cleand_text
            # key, wav_path, spkid, language, raw_text
            strs = line.strip().split("|")
            spk = strs[2]


            seqid = [int(e) for e in strs[6].split()]
            # tag = strs[7].split()
            cs = strs[7].split()
            res = []
            tmp = [cs[0]]
            flag = cs[0]
            for i in range(1,len(cs)):
                if (cs[i] == 'SPACE') or (cs[i] == flag):
                    tmp.append(flag)
                else:
                    flag = cs[i]
                    res.extend(tmp)
                    tmp = [cs[i]]
            res.extend(tmp)
            tag = res

            assert len(seqid) == len(tag)
            text = LongTensor(seqid)
            tag = LongTensor([self.tag2id[e] for e in tag])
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

            cond_wave_clip = get_prompt_slice(wav, 7, 2, self.sample_rate, self.is_eval)
            cond_mel = self.mel_extractor(cond_wave_clip)[0]
        except:
            print(f"Warning: {wav_path} processing error, skip!")
            return None

        if text.shape[0] > 300 or raw_mel.shape[1] > 2400:
            print(f"Warning: {wav_path} text len {text.shape[0]} exceed 300 or raw mel len {raw_mel.shape[1]} exceed 2400.")
            return None

        return text, raw_mel, cond_mel, wav_length, tag, self.spk2id[spk]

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
        tags = []
        spks = []
        for sample in batch:
            text, raw_mel, cond_mel, wav, tag, spk = sample
            text = F.pad(text, (0, max_text_len-len(text)), value=0)
            texts.append(text)
            raw_mels.append(F.pad(raw_mel, (0, max_raw_mel_len-raw_mel.shape[1]), value=0))
            cond_mels.append(F.pad(cond_mel, (0, max_cond_mel_len-cond_mel.shape[1]), value=0))

            tag = F.pad(tag, (0, max_text_len-len(tag)), value=0)
            tags.append(tag)

            spks.append(spk)

        padded_raw_mel = torch.stack(raw_mels)
        padded_cond_mel = torch.stack(cond_mels)
        padded_texts = torch.stack(texts)
        padded_tags = torch.stack(tags)

        return {
            'padded_text': padded_texts,
            'text_lengths': LongTensor(text_lens),
            'padded_raw_mel': padded_raw_mel,
            'raw_mel_lengths': LongTensor(raw_mel_lens),
            'padded_cond_mel': padded_cond_mel,
            'cond_mel_lengths': LongTensor(cond_mel_lens),
            'wav_lens': LongTensor(wav_lens),
            'padded_tags': padded_tags,
            'speakers': LongTensor(spks)
        }
