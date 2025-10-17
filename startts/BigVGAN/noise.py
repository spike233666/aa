import os
import numpy as np
from scipy.io import wavfile
import torchaudio
from librosa.util import normalize
import random

MAX_WAV_VALUE = 32768.0


def sin_noise(frequency, amplitude, duration, length):
    # frequency = 440  # 音调频率（Hz）80 1200
    # amplitude = 1.0  # 振幅 0.2
    # duration = 2.0   # 持续时间（秒）
    # fs = 24000       # 采样率

    # 创建电流声波形
    t = np.linspace(0, duration, length, False)
    x = np.sin(2*np.pi*frequency*t) * amplitude

    return x


def musa_noise(power, length, sample_rate=24000):
    noise_power = power**2  # 0.0002 0.001
    time_length = length / sample_rate
    noise_scale = np.sqrt(noise_power * time_length)  # 计算噪声幅值
    noise = np.random.normal(scale=noise_scale, size=length)

    return noise



def augment_audio(audio_data, sample_rate, ratio=0.6):
    if random.uniform(0, 1) < ratio:
        return audio_data
    else:
        if random.uniform(0, 1) < 0.3:
            frequency = random.randint(80, 12000)
            amplitude = random.uniform(2, 5) * 0.1
            duration = len(audio_data) / sample_rate
            noise = sin_noise(frequency, amplitude, duration, len(audio_data))

        else:
            power = random.uniform(2, 10) * 0.0001
            noise = musa_noise(power, len(audio_data), sample_rate)

        noisy_audio = audio_data + noise
        return noisy_audio


'''
audio_data, sample_rate = torchaudio.load('/speechfs01/users/siyi/startts/startts/codec_decoder/generated_files/009.wav')
audio_data = audio_data[0].numpy()

noisy_audio = augment_audio(audio_data, sample_rate)

noisy_audio = noisy_audio * MAX_WAV_VALUE
noisy_audio = noisy_audio.astype('int16')
wavfile.write('output_audio.wav', sample_rate, noisy_audio)
'''
