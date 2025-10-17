import numpy as np
from scipy.io import wavfile
import torchaudio
from librosa.util import normalize

MAX_WAV_VALUE = 32768.0

# 读取音频文件
# sample_rate, audio_data=wavfile.read('/speechfs01/users/siyi/startts/startts/codec_decoder/generated_files/009.wav')
audio_data, sample_rate = torchaudio.load('/speechfs01/users/siyi/startts/startts/codec_decoder/generated_files/009.wav')
audio_data = audio_data[0].numpy()
print(audio_data)


# 生成Musa噪声
'''
duration = len(audio_data) / sample_rate
time = np.linspace(0, duration, len(audio_data))
musa_noise = np.random.normal(0, 1, len(audio_data)) * np.sqrt(time)
'''

'''
noise_power = 0.0002**2  # 0.0002 0.001
time_length = len(audio_data) / sample_rate
noise_scale = np.sqrt(noise_power * time_length)  # 计算噪声幅值
musa_noise = np.random.normal(scale=noise_scale, size=len(audio_data))
print(np.min(musa_noise), np.max(musa_noise))

# 添加Musa噪声到音频信号
noisy_audio = audio_data + musa_noise
'''

noise = np.random.randn(len(audio_data))
noisy_audio = audio_data + 0.01 * noise

# 保存处理后的音频文件
# wavfile.write('output_audio.wav', sample_rate, noisy_audio)

noisy_audio = noisy_audio * MAX_WAV_VALUE
noisy_audio = noisy_audio.astype('int16')
wavfile.write('output_audio.wav', sample_rate, noisy_audio)


exit()




from pydub import AudioSegment
import numpy as np

# 加载音频文件
audio = AudioSegment.from_file("/speechfs01/data/tts/bilibili/auto/cmn_tts_20230101_20231120/select/flac_cut/life_740099022_1099073777_1586963_19.flac", format="wav")

# 音频转化为numpy数组
audio_array = np.array(audio.get_array_of_samples())

# 创建噪声
noise_amplitude = 1000  # 噪声振幅
noise = np.random.normal(scale=noise_amplitude, size=len(audio_array))

# 添加噪声到音频
noisy_audio = audio_array + noise

# 创建带有噪声的音频对象
noisy_audio = AudioSegment(
    data=noisy_audio.astype(np.int16).tobytes(),
    frame_rate=audio.frame_rate,
    channels=audio.channels,
    sample_width=audio.sample_width
)

# 保存带有噪声的音频文件
noisy_audio.export("output_audio.wav", format="wav")
