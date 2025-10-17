import torch
import torchaudio
import numpy as np
from librosa.util import normalize
from scipy.io.wavfile import write
from scipy.io.wavfile import read

MAX_WAV_VALUE = 32768.0

def load_wav(full_path):
    sampling_rate, data = read(full_path)
    return data, sampling_rate

audio, sr = torchaudio.load('/speechfs01/users/siyi/startts/startts/codec_decoder/generated_files/009.wav')
audio = audio[0].numpy()

# audio, sampling_rate = load_wav('/speechfs01/users/siyi/startts/startts/codec_decoder/generated_files/009.wav')


# audio = audio / MAX_WAV_VALUE
# audio = normalize(audio)*0.95


audio = audio * MAX_WAV_VALUE
audio = audio.astype('int16')
write('test.wav', 24000, audio)
