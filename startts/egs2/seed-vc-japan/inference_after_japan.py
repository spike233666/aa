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

# 配置
class Config:
    
    DATA_INPUT_DIR = "/cubefs/users/spike/Eval_other/Eval_Japan"
    DATASET_NAME = "emo_test" 
    VQ_DIR = f"{DATA_INPUT_DIR}/{DATASET_NAME}/vq_embeddings"
    GPT_DIR = f"{DATA_INPUT_DIR}/{DATASET_NAME}/gpt_latents" 
    META_LST_PATH = f"{DATA_INPUT_DIR}/{DATASET_NAME}/meta.lst"
    #!need to change the output dir
    OUTPUT_DIR = f"{DATA_INPUT_DIR}/{DATASET_NAME}/synthesized_japan_test"
    resample_16k=True
    

    # *#base ckpt
    # DIT_CHECKPOINT = "/cubefs/users/haoen/speechfs02/users/siyi/workspace/seed-vc-maskgct/runs/output_bv1/DiT_epoch_00001_step_88000.pth"
    DIT_CHECKPOINT = "./checkpoints_backup/DiT_epoch_00000_step_340000.pth"
    DIT_CONFIG = "./configs/presets/config_dit_mel_seed_uvit_whisper_small_wavenet.yml"
    DEVICE = "cuda:0"

config = Config()
device = torch.device(config.DEVICE)
os.makedirs(config.OUTPUT_DIR, exist_ok=True)

def load_models():
    """加载推理模型"""
    print("Loading synthesis models...")
    
    model_config = yaml.safe_load(open(config.DIT_CONFIG, "r"))
    model_params = recursive_munch(model_config["model_params"])
    model_params.dit_type = 'DiT'
    
    model = MyModel(model_params, use_gpt_latent=True)
    model, _, _, _ = load_checkpoint2(model, None, config.DIT_CHECKPOINT, load_only_params=True, ignore_modules=[], is_distributed=False)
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

def parse_meta_lst(meta_path):
    """解析meta.lst文件"""
    data_items = []
    with open(meta_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()[:100]
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split('|')
            if len(parts) >= 4:
                data_items.append({
                    'target_wav': parts[0],
                    'ref_text': parts[1], 
                    'ref_wav': parts[2],
                    'target_text': parts[3]
                })
    return data_items

@torch.no_grad()
def synthesize_audio(vq_emb_path, gpt_latent_path, ref_wav_path, model, campplus_model, vocoder, semantic_fn, mel_fn, mel_fn_args):
    """音频合成 - 完全按照 batch_infer 逻辑"""
    sr = mel_fn_args['sampling_rate']
    diffusion_steps = 50
    length_adjust = 1.0
    inference_cfg_rate = 0.7
    
    # 加载参考音频
    ref_audio = librosa.load(ref_wav_path, sr=sr)[0]

    #!gk 在推理时也重采样
    if config.resample_16k:
        print("将参考音频先降到16k再升到22k")
        ref_audio_16k = librosa.resample(ref_audio, orig_sr=sr, target_sr=16000)
        ref_audio_fake22k = librosa.resample(ref_audio_16k, orig_sr=16000, target_sr=sr)
        ref_audio=ref_audio_fake22k

    ref_audio = torch.tensor(ref_audio[:sr*25]).unsqueeze(0).float().to(device)

    # 加载VQ和GPT latent
    S_alt = torch.load(vq_emb_path).to(device).transpose(1, 2)
    gpt_latent = torch.load(gpt_latent_path).to(device).unsqueeze(0).transpose(1, 2)
    gpt_latent = model.models['gpt_layer'](gpt_latent)
    
    # 融合特征
    gpt_len = min([gpt_latent.size(1), S_alt.size(1)])
    gpt_latent = gpt_latent[:, :gpt_len, :]
    S_alt = S_alt[:, :gpt_len, :]
    S_alt = S_alt + gpt_latent

    # 提取参考音频特征
    ori_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)
    S_ori = semantic_fn(ori_waves_16k)
    mel2 = mel_fn(ref_audio)
    target_lengths = torch.LongTensor([int(S_alt.shape[1]*1.72*length_adjust)]).to(device)
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(device)

    feat2 = torchaudio.compliance.kaldi.fbank(ori_waves_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = campplus_model(feat2.unsqueeze(0))

    # 长度调节
    cond, *_ = model.models['length_regulator'](S_alt, ylens=target_lengths, n_quantizers=3, f0=None)
    prompt_condition, *_ = model.models['length_regulator'](S_ori, ylens=target2_lengths, n_quantizers=3, f0=None)

    # CFM推理 - 核心逻辑
    cat_condition = torch.cat([prompt_condition, cond], dim=1)
    with torch.autocast(device_type=device.type, dtype=torch.float16):
        vc_target = model.models['cfm'].inference(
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
    vc_wave = vocoder(vc_target.float()).squeeze()[None, :]
    return vc_wave, sr

def main():
    print("Starting FHE After Pipeline - Audio Synthesis...")
    
    # 检查路径
    for path, name in [(config.VQ_DIR, "VQ directory"), (config.GPT_DIR, "GPT directory"), (config.META_LST_PATH, "Meta file")]:
        if not os.path.exists(path):
            print(f"❌ {name} not found: {path}")
            return
    
    # 加载模型
    model, campplus_model, vocoder, semantic_fn, mel_fn, mel_fn_args = load_models()
    
    # 解析测试集
    test_items = parse_meta_lst(config.META_LST_PATH)
    print(f"Found {len(test_items)} test items")
    
    # 批量合成
    success_count = 0
    for idx, item in enumerate(tqdm(test_items, desc="Synthesizing")):
        try:
            target_wav_path = item['target_wav']
            ref_wav_path = item['ref_wav']
            
            base_name = Path(target_wav_path).stem
            vq_emb_path = Path(config.VQ_DIR) / f"{base_name}.vq.pt"
            gpt_latent_path = Path(config.GPT_DIR) / f"{base_name}.latent.pt"
            output_path = Path(config.OUTPUT_DIR) / f"{base_name}_synthesized.wav"
            
            # 检查输入文件
            if not all([vq_emb_path.exists(), gpt_latent_path.exists(), os.path.exists(ref_wav_path)]):
                if not vq_emb_path.exists():
                    print("vq not found")
                if not gpt_latent_path.exists():
                    print("latent not found")
                if not os.path.exists(ref_wav_path):
                    print("ref_wav not found")
                continue
            
            if output_path.exists():
                success_count += 1
                continue
            
            # 合成音频
            synthesized_audio, sr = synthesize_audio(
                vq_emb_path, gpt_latent_path, ref_wav_path,
                model, campplus_model, vocoder, semantic_fn, mel_fn, mel_fn_args
            )
            
            torchaudio.save(output_path, synthesized_audio.cpu(), sr)
            success_count += 1
            
            if (idx + 1) % 10 == 0:
                print(f"Synthesized {idx + 1}/{len(test_items)}, Success: {success_count}")
            
        except Exception as e:
            print(f"❌ Failed on item {idx}: {e}")
            continue
    
    print(f"Synthesis completed! Successfully processed {success_count}/{len(test_items)} items")
    print(f"Output: {config.OUTPUT_DIR}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vq-dir", type=str, help="VQ embeddings directory")
    parser.add_argument("--gpt-dir", type=str, help="GPT latents directory") 
    parser.add_argument("--meta-lst", type=str, help="Meta list file")
    parser.add_argument("--output", type=str, help="Output directory")
    parser.add_argument("--dit-checkpoint", type=str, help="DiT checkpoint path")
    parser.add_argument("--dit-config", type=str, help="DiT config path")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    
    args = parser.parse_args()
    
    # 覆盖默认配置
    if args.vq_dir: config.VQ_DIR = args.vq_dir
    if args.gpt_dir: config.GPT_DIR = args.gpt_dir
    if args.meta_lst: config.META_LST_PATH = args.meta_lst
    if args.output: config.OUTPUT_DIR = args.output
    if args.dit_checkpoint: config.DIT_CHECKPOINT = args.dit_checkpoint
    if args.dit_config: config.DIT_CONFIG = args.dit_config
    if args.device: config.DEVICE = args.device
        
    main()
