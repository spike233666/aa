# PYTHONPATH=/speechfs02/users/haoen/startts python inference_fhe_after.py
"""
FHE After Pipeline - Audio Synthesis from VQ embeddings and GPT latents
配合 inference_fhe_pipeline.py 使用，用于 SeedTTS 测试集评估
"""
import os
import torch
import torchaudio
import librosa
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm

from modules.commons import str2bool, load_checkpoint2, MyModel, recursive_munch
from hf_utils import load_custom_model_from_hf

class Inference_SeedVC:
    def __init__(
            self,
            dit_config,
            dit_checkpoint,
            device
            ):
        model, campplus_model, vocoder, semantic_fn, mel_fn, mel_fn_args=self.build_seedvc_models(dit_config,dit_checkpoint,device)
        self.model, self.campplus_model, self.vocoder, self.semantic_fn, self.mel_fn, self.mel_fn_args = model, campplus_model, vocoder, semantic_fn, mel_fn, mel_fn_args
        

    def build_seedvc_models(self,dit_config,dit_checkpoint,device):
        """加载推理模型"""
        print("Loading synthesis models...")
        
        model_config = yaml.safe_load(open(dit_config, "r"))
        model_params = recursive_munch(model_config["model_params"])
        model_params.dit_type = 'DiT'
        
        model = MyModel(model_params, use_gpt_latent=True)
        model, _, _, _ = load_checkpoint2(model, None, dit_checkpoint, load_only_params=True, ignore_modules=[], is_distributed=False)
        model.eval().to(device)
        model.models['cfm'].estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
        
        # CAMPPlus 说话人编码器
        from modules.campplus.DTDNN import CAMPPlus
        campplus_ckpt_path = load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", config_filename=None)
        campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
        campplus_model.eval().to(device)
        
        # BigVGAN 声码器
        vocoder_type = model_params.vocoder.type
        if vocoder_type == 'bigvgan':
            from modules.bigvgan import bigvgan
            bigvgan_name = model_params.vocoder.name
            vocoder = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False)
            vocoder.remove_weight_norm()
            vocoder = vocoder.eval().to(device)
        else:
            raise ValueError(f"Unsupported vocoder type: {vocoder_type}")
        
        # wav2vecbert 语义提取器
        speech_tokenizer_type = model_params.speech_tokenizer.type
        if speech_tokenizer_type == 'wav2vecbert':
            from wav2vecbert_extract import Extract_wav2vectbert
            Extract_feature = Extract_wav2vectbert(device)
            
            def semantic_fn(waves_16k):
                speech = waves_16k.cpu().numpy()
                semantic_code, rec_feat = Extract_feature.feature_extract(speech)
                return rec_feat
        else:
            raise ValueError(f"Unsupported speech tokenizer type: {speech_tokenizer_type}")
        
        # mel谱参数
        sr = model_config["preprocess_params"]["sr"]
        mel_fn_args = {
            "n_fft": model_config['preprocess_params']['spect_params']['n_fft'],
            "win_size": model_config['preprocess_params']['spect_params']['win_length'],
            "hop_size": model_config['preprocess_params']['spect_params']['hop_length'],
            "num_mels": model_config['preprocess_params']['spect_params']['n_mels'],
            "sampling_rate": sr,
            "fmin": model_config['preprocess_params']['spect_params'].get('fmin', 0),
            "fmax": None if model_config['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
            "center": False
        }
        
        from modules.audio import mel_spectrogram
        mel_fn = lambda x: mel_spectrogram(x, **mel_fn_args)
        
        print("Models loaded successfully!")
        return model, campplus_model, vocoder, semantic_fn, mel_fn, mel_fn_args
    

    @torch.no_grad()
    def synthesize_audio(self,vq_emb, gpt_latent,ref_wav_path,device,resample_16k=True):
        """音频合成
        vq_emb: [1,1024 , T]，VQ embedding
        gpt_latent: [1280, T]，GPT latent
        ref_wav_path: 参考音频路径
        返回：
        vc_wave: [1, L]，合成音频
        sr: 采样率
        """
        print(vq_emb.shape)
        print(gpt_latent.shape)
        sr = self.mel_fn_args['sampling_rate']
        diffusion_steps = 50
        length_adjust = 1.0
        inference_cfg_rate = 0.7
        
        # 加载参考音频
        ref_audio = librosa.load(ref_wav_path, sr=sr)[0]

        #!gk 在推理时也重采样
        if resample_16k:
            print("将参考音频先降到16k再升到22k")
            ref_audio_16k = librosa.resample(ref_audio, orig_sr=sr, target_sr=16000)
            ref_audio_fake22k = librosa.resample(ref_audio_16k, orig_sr=16000, target_sr=sr)
            ref_audio=ref_audio_fake22k

        ref_audio = torch.tensor(ref_audio[:sr*25]).unsqueeze(0).float().to(device)

        # 加载VQ和GPT latent
        S_alt = vq_emb.to(device).transpose(1, 2)
        gpt_latent = gpt_latent.to(device).unsqueeze(0).transpose(1, 2)
        gpt_latent = self.model.models['gpt_layer'](gpt_latent)
        
        # 融合特征
        gpt_len = min([gpt_latent.size(1), S_alt.size(1)])
        gpt_latent = gpt_latent[:, :gpt_len, :]
        S_alt = S_alt[:, :gpt_len, :]
        S_alt = S_alt + gpt_latent

        # 提取参考音频特征
        ori_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)
        S_ori = self.semantic_fn(ori_waves_16k)
        mel2 = self.mel_fn(ref_audio)
        target_lengths = torch.LongTensor([int(S_alt.shape[1]*1.72*length_adjust)]).to(device)
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(device)

        feat2 = torchaudio.compliance.kaldi.fbank(ori_waves_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = self.campplus_model(feat2.unsqueeze(0))

        # 长度调节
        cond, *_ = self.model.models['length_regulator'](S_alt, ylens=target_lengths, n_quantizers=3, f0=None)
        prompt_condition, *_ = self.model.models['length_regulator'](S_ori, ylens=target2_lengths, n_quantizers=3, f0=None)

        # CFM推理 - 核心逻辑
        cat_condition = torch.cat([prompt_condition, cond], dim=1)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16):
            vc_target = self.model.models['cfm'].inference(
                cat_condition,
                torch.LongTensor([cat_condition.size(1)]).to(device),
                mel2,
                style2,
                None,
                diffusion_steps,
                inference_cfg_rate=inference_cfg_rate
            )
            vc_target = vc_target[:, :, target2_lengths:]

        # 声码器生成音频
        vc_wave = self.vocoder(vc_target.float()).squeeze()[None, :]
        return vc_wave, sr


if __name__ == '__main__':
    DIT_CHECKPOINT = "/cubefs/users/haoen/speechfs02/users/haoen/startts/startts/egs2/seed-vc-japan/runs/output-gpt-new-v1-japan/DiT_epoch_00000_step_290000.pth"
    DIT_CONFIG = "/cubefs/users/haoen/speechfs02/users/haoen/startts/startts/egs2/seed-vc-fhe-0821/runs/output-gpt-new-v1/config_dit_mel_seed_uvit_whisper_small_wavenet.yml"
    device = "cuda:0"
    seedvc_pipeline=Inference_SeedVC(DIT_CONFIG,DIT_CHECKPOINT,device)
    vq_emb_path="/cubefs/users/spike/Eval_other/Eval_Japan/emo_test/vq_embeddings/1.vq.pt"
    gpt_latent_path="/cubefs/users/spike/Eval_other/Eval_Japan/emo_test/gpt_latents/1.latent.pt"
    vq_emb=torch.load(vq_emb_path)
    gpt_latent=torch.load(gpt_latent_path)
    ref_wav_path="/speechfs02/users/siyi/workspace/emodata/prompt/01_angry_1.wav"
    vc_wave, sr=seedvc_pipeline.synthesize_audio(vq_emb,gpt_latent,ref_wav_path,device)
    torchaudio.save("output.wav", vc_wave.cpu(), sr)