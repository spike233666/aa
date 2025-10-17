# Adapted from https://github.com/jik876/hifi-gan under the MIT license.
#   LICENSE is in incl_licenses directory.

from __future__ import absolute_import, division, print_function, unicode_literals

import glob
import os
import numpy as np
import argparse
import json
import torch
import torchaudio
from scipy.io.wavfile import write
from env import AttrDict
from meldataset import MAX_WAV_VALUE, mel_spectrogram
from models import BigVGAN as Generator

from audio import load_audio

h = None
device = None
torch.backends.cudnn.benchmark = False


def load_checkpoint(filepath, device):
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(filepath, map_location=device)
    print("Complete.")
    return checkpoint_dict


def scan_checkpoint(cp_dir, prefix):
    pattern = os.path.join(cp_dir, prefix + '*')
    cp_list = glob.glob(pattern)
    if len(cp_list) == 0:
        return ''
    return sorted(cp_list)[-1]


def inference(a, h):
    generator = Generator(h).to(device)

    state_dict_g = load_checkpoint(a.checkpoint_file, device)
    generator.load_state_dict(state_dict_g['generator'])

    os.makedirs(a.output_dir, exist_ok=True)

    generator.eval()
    generator.remove_weight_norm()

    with open('filelists/val.list') as f:
        lines = f.readlines()
        for ind, line in enumerate(lines):
            wav_path = line.strip().split('|')[1]
            latent_path = '/speechfs01/users/siyi/startts/startts/gen_latent/latents/' + wav_path
            latent_path = latent_path.replace('.flac', '.pt').replace('.wav', '.pt')

            gpt_latent = torch.load(latent_path)
            gpt_latent = gpt_latent.to(device)

            wav = load_audio(wav_path, 24000)
            mel_ref = mel_spectrogram(wav.squeeze(1), h.n_fft, h.num_mels, h.sampling_rate, h.hop_size, h.win_size, h.fmin, h.fmax_for_loss)
            print(gpt_latent.shape, mel_ref.shape)

            with torch.no_grad():
                y_g_hat, _ = generator(gpt_latent, mel_ref.transpose(1,2).to(device))
            print(y_g_hat.shape, gpt_latent.shape)


            output_file = os.path.join(a.output_dir, '{}.wav'.format(str(ind).zfill(3)))
            torchaudio.save(output_file, y_g_hat.squeeze(0).detach().cpu(), 24000)

            '''
            audio = y_g_hat.squeeze()
            audio = audio * MAX_WAV_VALUE
            audio = audio.cpu().numpy().astype('int16')
            write(output_file, h.sampling_rate, audio)
            print(output_file)
            '''


def main():
    print('Initializing Inference Process..')

    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', default='generated_files_from_val')
    parser.add_argument('--checkpoint_file', default='exp/bigvgan/g_00330000')
    a = parser.parse_args()

    config_file = os.path.join(os.path.split(a.checkpoint_file)[0], 'config.json')
    with open(config_file) as f:
        data = f.read()

    global h
    json_config = json.loads(data)
    h = AttrDict(json_config)

    torch.manual_seed(h.seed)
    global device
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    inference(a, h)


if __name__ == '__main__':
    main()

