import librosa
import soundfile as sf
import augment
import torch

# 加载音频文件
audio_path = '/speechfs01/data/tts/bilibili/auto/cmn_tts_20230101_20231120/select/flac_cut/game_788346310_1263265728_8208265_52.flac'
y, sr = librosa.load(audio_path, sr=16000)  # sr=None保持原始采样率


y = augment.EffectChain().tempo('0.75').apply(torch.tensor(y), src_info={'rate': 16000})
y = y.squeeze(0).numpy()


# 检测静音段，默认阈值是0.01，可以根据需要调整
intervals = librosa.effects.split(y, top_db=25)  # top_db是阈值，可以根据需要调整
end_int = int((intervals[-1][1] * 2 + y.shape[0]) / 3)
y_trimmed = y[:end_int]
sf.write('trimmed_audio.wav', y_trimmed, sr)  # 使用soundfile库保存音频文件
print(sr)
