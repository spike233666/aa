import numpy as np
from scipy.io import wavfile
import torchaudio
from librosa.util import normalize
from scipy.signal import lfilter

MAX_WAV_VALUE = 32768.0

def add_distortion(sound, drive=575):
    # 将音频信号转换为数组
    sound_array = np.array(sound)
    # 应用低通滤波器和限制器来添加电音效果
    distorted_sound = lfilter([1 - drive/1000], [1, -drive/1000], sound_array)
    return distorted_sound


# 读取音频文件
# sample_rate, audio_data=wavfile.read('/speechfs01/users/siyi/startts/startts/codec_decoder/generated_files/009.wav')
audio_data, sample_rate = torchaudio.load('/speechfs01/users/siyi/startts/startts/codec_decoder/generated_files/009.wav')
audio_data = audio_data[0].numpy()
print(audio_data)

distorted_sound_array = add_distortion(audio_data)
print(distorted_sound_array)

noisy_audio = distorted_sound_array * MAX_WAV_VALUE
noisy_audio = noisy_audio.astype('int16')
wavfile.write('output_audio.wav', sample_rate, noisy_audio)

exit()


from pydub import AudioSegment
import numpy as np
from scipy.signal import lfilter

def add_distortion(sound, drive=175):
    # 将音频信号转换为数组
    sound_array = np.array(sound)
    # 应用低通滤波器和限制器来添加电音效果
    distorted_sound = lfilter([1 - drive/1000], [1, -drive/1000], sound_array)
    return distorted_sound

# 加载音频文件
sound = AudioSegment.from_file("path_to_your_audio_file.wav")
# 将音频转换为数组
sound_array = np.array(sound.get_array_of_samples())
# 给语音添加电音效果
distorted_sound_array = add_distortion(sound_array)
# 将处理后的音频转换回音频片段
distorted_sound = AudioSegment(distorted_sound_array.tobytes(), sample_width=sound.sample_width, frame_rate=sound.frame_rate, channels=sound.channels)
# 导出新的音频文件
distorted_sound.export("distorted_output.wav", format="wav")

