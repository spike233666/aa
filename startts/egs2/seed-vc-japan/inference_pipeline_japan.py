# PYTHONPATH=/speechfs02/users/haoen/startts python inference_fhe_pipeline.py
"""
FHE Pipeline for SeedTTS Evaluation
Integrated pipeline for text tokenization, VQ code extraction, and GPT latent generation
"""
import os
import re
import torch
import torchaudio
import sentencepiece as spm
from tqdm import tqdm
from pathlib import Path
from omegaconf import OmegaConf
import safetensors
from huggingface_hub import hf_hub_download

from startts.utils.checkpoint import load_checkpoint
from startts.egs2.base.model_emo import UnifiedVoice
from transformers import SeamlessM4TFeatureExtractor
from startts.egs2.emo.maskgct_utils import build_semantic_model, build_semantic_codec, load_config, build_s2a_model, build_acoustic_codec, Inference_Pipeline
from startts.utils.utils import tokenize_by_CJK_char
from startts.egs2.emo.get_filelist import SponBehavior
from tokenizer import get_tokenizer

#为了加载mp3格式音频。
torchaudio.set_audio_backend("soundfile")
# ============ 配置 ============
class Config:
    # 测试集路径
    META_LST_PATH = "/cubefs/users/spike/Eval_other/Eval_Japan/emo_test/meta.lst"
    
    # 输出路径
    OUTPUT_DIR = "/cubefs/users/spike/Eval_other/Eval_Japan/emo_test"
    VQ_SAVE_DIR = os.path.join(OUTPUT_DIR, "vq_embeddings")
    GPT_SAVE_DIR = os.path.join(OUTPUT_DIR, "gpt_latents")
    
    # 模型路径
    BPE_MODEL = 'Gptlatent_model/bpe.model'
    GPT_CONFIG = 'data/gpt.yaml'
    SEMANTIC_STATS = './MaskGCT_model/wav2vec2bert_stats.pt'
    MASKGCT_CONFIG = "./MaskGCT_model/maskgct.json"
    
    #语言,如果meta.lst中没有指定语言，则使用下面的语言
    LANG = "ZH" #JA, ZH, EN

    # 设备
    DEVICE = "cuda:0"

    

# ============ 全局变量 ============
config = Config()
device = config.DEVICE

# 创建输出目录
os.makedirs(config.VQ_SAVE_DIR, exist_ok=True)
os.makedirs(config.GPT_SAVE_DIR, exist_ok=True)

# ============ 文本处理模块 ============
class TextProcessor:
    def __init__(self):
        # self.tokenizer = spm.SentencePieceProcessor()
        # self.tokenizer.load(config.BPE_MODEL)
        self.tokenizer = get_tokenizer(multilingual = True)
        self.text_process = SponBehavior()
    
    def clean_and_tokenize(self, text: str, target_language: str = "JA", pinyin_fallback: str = "None") -> torch.LongTensor:
        print(target_language)
        if text == "None":
            pinyin_ = self.text_process.pinyin_match(pinyin_fallback)
            pinyins = tokenize_by_CJK_char(pinyin_).split()
            cleand_text = " ".join(pinyins)
        else:
            cleand_text = self.text_process.clean_pattern.sub(lambda x: self.text_process.rep_map[x.group()], text)
            pattern1 = r"([!?…,.'-])([,.])"
            pattern2 = r"([!?…,.'-])([?!])"
            cleand_text = re.sub(pattern1, r"\g<1>", cleand_text.replace("#4", " .").replace("#1", " ")
                                 .replace("#2", " ").replace("#3", " ").replace("%", " ")
                                 .replace("/", " ").replace("——", ","))
            cleand_text = re.sub(pattern2, r"\g<2>", cleand_text)
            cleand_text = tokenize_by_CJK_char(cleand_text)


        cleand_text = f'<|{target_language.lower()}|> '+cleand_text #JA, ZH, EN
        token_ids = self.tokenizer.encode(cleand_text, allowed_special='all')
        print(cleand_text)
        print(token_ids)
        # token_ids = self.tokenizer.encode(cleand_text)
        return torch.LongTensor(token_ids)

# ============ VQ & GPT 提取模块 ============
class FeatureExtractor:
    def __init__(self):
        self.load_models()
    
    def load_models(self):
        print("Loading models...")
        
        # GPT模型
        gpt_cfg = OmegaConf.load(config.GPT_CONFIG)
        self.gpt = UnifiedVoice(**gpt_cfg.gpt)
        load_checkpoint(self.gpt, gpt_cfg.gpt_checkpoint)
        self.gpt = self.gpt.to(device).eval()
        self.gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)
        
        # Semantic模型
        self.extract_features = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        self.semantic_model, self.semantic_mean, self.semantic_std = build_semantic_model(config.SEMANTIC_STATS)
        self.semantic_model = self.semantic_model.to(device).eval()
        
        # MaskGCT相关模型
        maskgct_cfg = load_config(config.MASKGCT_CONFIG)
        self.semantic_codec = build_semantic_codec(maskgct_cfg.model.semantic_codec)
        semantic_code_ckpt = hf_hub_download("amphion/MaskGCT", filename="semantic_codec/model.safetensors")
        safetensors.torch.load_model(self.semantic_codec, semantic_code_ckpt)
        self.semantic_codec = self.semantic_codec.to(device)
        
        # Acoustic codec
        codec_encoder, codec_decoder = build_acoustic_codec(maskgct_cfg.model.acoustic_codec, device)
        codec_encoder_ckpt = hf_hub_download("amphion/MaskGCT", filename="acoustic_codec/model.safetensors")
        codec_decoder_ckpt = hf_hub_download("amphion/MaskGCT", filename="acoustic_codec/model_1.safetensors")
        safetensors.torch.load_model(codec_encoder, codec_encoder_ckpt)
        safetensors.torch.load_model(codec_decoder, codec_decoder_ckpt)
        
        # S2A model
        s2a_model_1layer = build_s2a_model(maskgct_cfg.model.s2a_model.s2a_1layer, device)
        s2a_model_full = build_s2a_model(maskgct_cfg.model.s2a_model.s2a_full, device)
        s2a_1layer_ckpt = hf_hub_download("amphion/MaskGCT", filename="s2a_model/s2a_model_1layer/model.safetensors")
        s2a_full_ckpt = hf_hub_download("amphion/MaskGCT", filename="s2a_model/s2a_model_full/model.safetensors")
        safetensors.torch.load_model(s2a_model_1layer, s2a_1layer_ckpt)
        safetensors.torch.load_model(s2a_model_full, s2a_full_ckpt)
        
        self.maskgct_pipeline = Inference_Pipeline(
            self.semantic_model, self.semantic_codec, self.semantic_mean, self.semantic_std,
            codec_encoder, codec_decoder, s2a_model_1layer, s2a_model_full
        )
        
        print("Models loaded successfully!")
    
    def process_wav(self, wav_path):
        print(wav_path)
        wav, sr = torchaudio.load(wav_path)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        return wav
    
    @torch.no_grad()
    def get_emb(self, input_features, attention_mask):
        vq_emb = self.semantic_model(input_features=input_features, attention_mask=attention_mask, output_hidden_states=True)
        feat = vq_emb.hidden_states[17]
        return (feat - self.semantic_mean.to(feat)) / self.semantic_std.to(feat)
    
    @torch.no_grad()
    def extract_vq_code(self, cond_emb: torch.Tensor, text_token: torch.Tensor):
        # GPT inference parameters
        top_p, top_k, temperature = 0.8, 30, 0.8
        autoregressive_batch_size, length_penalty = 1, 0.0
        num_beams, repetition_penalty = 3, 10.0
        max_mel_tokens = 600

        cond_emb = cond_emb.to(device)
        spk_conditioning = emo_conditioning = cond_emb
        text_token = text_token.to(device)
        if text_token.ndim == 1:
            text_token = text_token.unsqueeze(0)

        codes = self.gpt.inference_speech(
            spk_conditioning, text_token, emo_conditioning,
            cond_mel_lengths=torch.tensor([spk_conditioning.shape[-1]], device=text_token.device),
            emo_cond_mel_lengths=torch.tensor([emo_conditioning.shape[-1]], device=text_token.device),
            do_sample=True, top_p=top_p, top_k=top_k, temperature=temperature,
            num_return_sequences=autoregressive_batch_size, length_penalty=length_penalty,
            num_beams=num_beams, repetition_penalty=repetition_penalty,
            max_generate_length=max_mel_tokens
        )

        code = codes[0]
        eos_token = 8193
        eos_indices = (code == eos_token).nonzero(as_tuple=False)
        if eos_indices.numel() > 0:
            cutoff = eos_indices[0].item() + 1
            code = code[:cutoff-1]
        return code
    
    @torch.no_grad()
    def extract_gpt_latent(self, cond_emb: torch.Tensor, text_token: torch.Tensor, vq_code: torch.Tensor):
        cond_emb = cond_emb.to(device)
        if text_token.ndim == 1:
            text_token = text_token.unsqueeze(0)
        text_token = text_token.to(device)
        text_token_len = torch.tensor([text_token.shape[-1]]).to(device)
        vq_code = vq_code.unsqueeze(0).to(device)

        latent, text_lens_out, code_lens_out = self.gpt(
            cond_emb, text_token, text_token_len, vq_code,
            torch.tensor([vq_code.shape[-1]], device=text_token.device),
            cond_emb,
            cond_mel_lengths=torch.tensor([cond_emb.shape[-1]], device=text_token.device),
            emo_cond_mel_lengths=torch.tensor([cond_emb.shape[-1]], device=text_token.device),
            return_latent=True, clip_inputs=False
        )


        latent = latent.transpose(1, 2)
        vq_len = vq_code.shape[-1]
        latent_gpt = torch.zeros(latent.size(0), latent.size(1), vq_len).to(device)
        for i, tmp, t_len in zip(range(latent.size(0)), latent, text_lens_out):
            latent_gpt[i, :, :vq_len] = tmp[:, t_len: t_len + vq_len]
        
        return latent_gpt.squeeze(0).cpu()

# ============ Pipeline主函数 ============
def parse_meta_lst(meta_path):
    """解析 seedtts 测试集 meta.lst文件"""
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
                    'target_text': parts[3],
                })
                if len(parts) > 4:
                    data_items[-1]['target_language'] = parts[4]
    return data_items

def main():
    print("Starting FHE Pipeline for SeedTTS Evaluation...")
    
    # 检查必要路径
    if not os.path.exists(config.META_LST_PATH):
        print(f"❌ Meta file not found: {config.META_LST_PATH}")
        return
    
    if not os.path.exists(config.BPE_MODEL):
        print(f"❌ BPE model not found: {config.BPE_MODEL}")
        return
        
    if not os.path.exists(config.GPT_CONFIG):
        print(f"❌ GPT config not found: {config.GPT_CONFIG}")
        return
    
    # 初始化组件
    print("Initializing components...")
    text_processor = TextProcessor()
    feature_extractor = FeatureExtractor()
    
    # 解析测试集
    print(f"Parsing meta file: {config.META_LST_PATH}")
    test_items = parse_meta_lst(config.META_LST_PATH)
    print(f"Found {len(test_items)} test items")
    
    # 批量处理
    success_count = 0
    for idx, item in enumerate(tqdm(test_items, desc="Processing")):
        try:
            target_wav_path = item['target_wav']
            ref_wav_path = item['ref_wav']
            target_text = item['target_text']
            target_language = item.get('target_language', config.LANG)
            
            # 生成输出文件名（基于target_wav的basename）
            base_name = Path(target_wav_path).stem
            vq_save_path = Path(config.VQ_SAVE_DIR) / f"{base_name}.vq.pt"
            gpt_save_path = Path(config.GPT_SAVE_DIR) / f"{base_name}.latent.pt"
            
            # 跳过已存在的文件
            if vq_save_path.exists() and gpt_save_path.exists():
                success_count += 1
                continue
            
            # 验证文件存在
            if not os.path.exists(ref_wav_path):
                print(f"⚠️ Ref wav not found: {ref_wav_path}")
                continue
            
            # 1. 文本token化
            text_token = text_processor.clean_and_tokenize(target_text,target_language)
            if text_token.numel() == 0:
                print(f"⚠️ Empty text token for: {target_text}")
                continue
            
            # 2. 处理参考音频
            ref_wav = feature_extractor.process_wav(ref_wav_path)
            if ref_wav.size(-1) == 0:
                print(f"⚠️ Empty ref wav: {ref_wav_path}")
                continue
                
            inputs = feature_extractor.extract_features(ref_wav, sampling_rate=16000, return_tensors="pt")
            input_features = inputs["input_features"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            cond_emb = feature_extractor.get_emb(input_features, attention_mask)
            
            # 3. 提取VQ code和GPT latent
            vq_code = feature_extractor.extract_vq_code(cond_emb, text_token)
            latent = feature_extractor.extract_gpt_latent(cond_emb, text_token, vq_code)
            vq_emb = feature_extractor.maskgct_pipeline.semantic_codec.quantizer.vq2emb(vq_code.unsqueeze(0).unsqueeze(0))
            
            # 4. 保存结果
            torch.save(vq_emb.cpu(), vq_save_path)
            torch.save(latent, gpt_save_path)
            
            success_count += 1
            
            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1}/{len(test_items)}, Success: {success_count}")
                print(f"  Latest: text_len={text_token.shape[0]}, vq_shape={vq_code.shape}, latent_shape={latent.shape}")
            
        except Exception as e:
            print(f"❌ Failed on item {idx} ({Path(item.get('target_wav', 'unknown')).name}): {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"Pipeline completed! Successfully processed {success_count}/{len(test_items)} items")
    print(f"VQ embeddings saved to: {config.VQ_SAVE_DIR}")
    print(f"GPT latents saved to: {config.GPT_SAVE_DIR}")

if __name__ == "__main__":
    main()
