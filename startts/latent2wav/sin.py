import numpy as np
from scipy.io import wavfile

MAX_WAV_VALUE = 32768.0
 
# 参数设置
frequency = 440  # 音调频率（Hz）80 1200
amplitude = 1.0  # 振幅 0.2
duration = 2.0   # 持续时间（秒）
fs = 24000       # 采样率
 
# 创建电流声波形
t = np.linspace(0, duration, int(duration*fs), False)
x = np.sin(2*np.pi*frequency*t) * amplitude


x = x * MAX_WAV_VALUE
x = x.astype('int16')
wavfile.write('sin_audio.wav', fs, x)


print(x.shape)
print(x)
