import torchaudio
import os
import glob
import re
import torch
import torch.nn.functional as F

import json
import numpy as np
from omegaconf import OmegaConf
import argparse
from startts.gpt.model import UnifiedVoice
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.checkpoint import load_checkpoint


model_dir = '202410'
config = '202410/config.yaml'
device = 'cuda:0'

cfg = OmegaConf.load(config)


## load gpt model ##
gpt = UnifiedVoice(**cfg.gpt)
gpt_path = os.path.join(model_dir, cfg.gpt_checkpoint)
load_checkpoint(gpt, gpt_path)
gpt = gpt.to(device)
gpt.eval()
print(">> GPT weights restored from:", gpt_path)
gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)


if __name__ == '__main__':
  cond_audios = glob.glob('test_wavs/*.wav')
  for cond_audio in cond_audios:
    spk = os.path.basename(cond_audio)[:-4]

    audio, sr = torchaudio.load(cond_audio)
    if audio.shape[0] > 1:
        audio = audio[0].unsqueeze(0)
    audio = torchaudio.transforms.Resample(sr, 24000)(audio)
    cond_mel = MelSpectrogramFeatures()(audio).to(device)
    print(f"cond_mel shape: {cond_mel.shape}")

    auto_conditioning = cond_mel
    conds = gpt.get_conditioning(auto_conditioning, torch.tensor([auto_conditioning.shape[-1]], device=device))
    print(f"conds shape: {conds.shape}")

    torch.save(conds.detach().cpu(), 'embeddings/{}.pt'.format(spk))
