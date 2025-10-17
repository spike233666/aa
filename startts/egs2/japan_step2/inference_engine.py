"""
重构后的推理引擎，分离初始化和推理逻辑，支持批量推理
"""
import torchaudio
import os
import re
import torch
import torch.nn.functional as F
import sentencepiece as spm
import sys
import json
import numpy as np
import argparse
from omegaconf import OmegaConf
from accelerate import load_checkpoint_and_dispatch
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import requests
import urllib.parse

from model_scode import UnifiedVoice
from startts.vqvae.xtts_dvae import DiscreteVAE
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.checkpoint import load_checkpoint
from startts.BigVGAN.models import BigVGAN as Generator
from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.utils.utils import tokenize_by_CJK_char

import librosa
from huggingface_hub import hf_hub_download
import json5
from transformers import SeamlessM4TFeatureExtractor
import safetensors
from startts.egs2.emo.maskgct_utils import build_semantic_model, build_semantic_codec, load_config, build_s2a_model, \
    build_acoustic_codec, Inference_Pipeline
import soundfile as sf

from startts.egs2.emo.get_filelist import SponBehavior
from tokenizer import get_tokenizer


class TTSInferenceEngine:
    """TTS推理引擎，负责模型初始化和推理"""

    def __init__(self, gpt_path: str, model_dir: str = '202502', config: str = 'config_scode_gpt.yaml'):
        """
        初始化推理引擎

        Args:
            gpt_path: GPT模型路径
            model_dir: 模型目录
            config: 配置文件路径
        """
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model_dir = model_dir
        self.config = config

        print(f"初始化推理引擎，使用设备: {self.device}")

        # 初始化所有组件
        self._load_config()
        self._load_tokenizer()
        self._load_gpt_model(gpt_path)
        self._load_maskgct_components()
        self._load_text_processor()

        print("推理引擎初始化完成")

    def _load_config(self):
        """加载配置文件"""
        self.cfg = OmegaConf.load(self.config)

    def _load_tokenizer(self):
        """加载分词器"""
        if 'gpt_vocab' in self.cfg.dataset:
            self.tokenizer = VoiceBpeTokenizer(os.path.join(self.model_dir, self.cfg.dataset['gpt_vocab']))
        else:
            self.tokenizer = get_tokenizer(multilingual=True)
            self.char_ratio = self.cfg.dataset.get('char_ratio', 0.5)
            self.pinyin_ratio_sen = self.cfg.dataset.get('pinyin_ratio_sen', 0.2)
        print("分词器加载完成")

    def _load_gpt_model(self, gpt_path: str):
        """加载GPT模型"""
        cfg_ = OmegaConf.load(self.config)
        self.gpt = UnifiedVoice(**cfg_.gpt)
        load_checkpoint(self.gpt, gpt_path)
        self.gpt = self.gpt.to(self.device)
        self.gpt.eval()
        print(f"GPT模型加载完成: {gpt_path}")
        self.gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)

    def _load_maskgct_components(self):
        """加载MaskGCT相关组件"""
        maskgct_cfg_path = "/speechfs03/users/siyi/Amphion/models/tts/maskgct/config/maskgct.json"
        maskgct_cfg = load_config(maskgct_cfg_path)

        # 特征提取器
        self.extract_features = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")

        # 语义模型
        semantic_model, semantic_mean, semantic_std = build_semantic_model(
            '/speechfs03/users/siyi/Amphion/models/tts/maskgct/ckpt/wav2vec2bert_stats.pt'
        )

        # 语义编解码器
        semantic_codec = build_semantic_codec(maskgct_cfg.model.semantic_codec)
        semantic_code_ckpt = hf_hub_download("amphion/MaskGCT", filename="semantic_codec/model.safetensors")
        safetensors.torch.load_model(semantic_codec, semantic_code_ckpt)
        semantic_model = semantic_model.to(self.device)
        semantic_codec = semantic_codec.to(self.device)

        # 声学编解码器
        codec_encoder, codec_decoder = build_acoustic_codec(maskgct_cfg.model.acoustic_codec, self.device)
        codec_encoder_ckpt = hf_hub_download("amphion/MaskGCT", filename="acoustic_codec/model.safetensors")
        codec_decoder_ckpt = hf_hub_download("amphion/MaskGCT", filename="acoustic_codec/model_1.safetensors")
        load_checkpoint_and_dispatch(codec_encoder, codec_encoder_ckpt, device_map={"": self.device})
        load_checkpoint_and_dispatch(codec_decoder, codec_decoder_ckpt, device_map={"": self.device})

        # S2A模型
        s2a_model_1layer = build_s2a_model(maskgct_cfg.model.s2a_model.s2a_1layer, self.device)
        s2a_model_full = build_s2a_model(maskgct_cfg.model.s2a_model.s2a_full, self.device)
        s2a_1layer_ckpt = hf_hub_download("amphion/MaskGCT", filename="s2a_model/s2a_model_1layer/model.safetensors")
        s2a_full_ckpt = hf_hub_download("amphion/MaskGCT", filename="s2a_model/s2a_model_full/model.safetensors")
        safetensors.torch.load_model(s2a_model_1layer, s2a_1layer_ckpt)
        safetensors.torch.load_model(s2a_model_full, s2a_full_ckpt)

        # 创建推理管道
        self.maskgct_pipeline = Inference_Pipeline(
            semantic_model, semantic_codec, semantic_mean, semantic_std,
            codec_encoder, codec_decoder, s2a_model_1layer, s2a_model_full
        )
        print("MaskGCT组件加载完成")

    def _load_text_processor(self):
        """加载文本处理器"""
        self.text_process = SponBehavior()
        print("文本处理器加载完成")

    def _preprocess_text(self, text: str, language: str = "ja") -> torch.Tensor:
        """
        预处理文本

        Args:
            text: 输入文本
            language: 语言代码

        Returns:
            处理后的文本token
        """
        # 清理文本
        text = self.text_process.clean_pattern.sub(
            lambda x: self.text_process.rep_map[x.group()], text
        )

        # 文本替换和清理
        pattern = r"([!?…,.'-])([,.])"
        repl = r"\g<1>"
        text = re.sub(pattern, repl,
                     text.replace('#4', '.').replace('#1', ' ').replace('#2', ' ')
                         .replace('#3', ' ').replace('%', ' ').replace('/', ' ')
                         .replace('——', ','))

        # 分词
        cleaned_text = tokenize_by_CJK_char(text)

        # 编码
        text_tokens = torch.IntTensor(
            self.tokenizer.encode(text=f'<|{language}|>' + cleaned_text, allowed_special='all')
        ).unsqueeze(0).to(self.device)

        text_tokens = F.pad(text_tokens, (0, 1), value=1)

        return text_tokens

    def _extract_speaker_embedding(self, audio_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        提取说话人嵌入

        Args:
            audio_path: 音频文件路径

        Returns:
            条件嵌入和语义编码
        """
        audio, _ = librosa.load(audio_path, sr=16000)
        inputs = self.extract_features(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs["input_features"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        cond_emb = self.maskgct_pipeline.get_emb(input_features, attention_mask)
        cond_scode = self.maskgct_pipeline.get_scode(cond_emb)

        return cond_emb, cond_scode

    def infer_single(self,
                    text: str,
                    speaker_audio_path: str,
                    language: str = "ja",
                    output_path: str = None,
                    inference_params: Dict = None) -> Tuple[np.ndarray, torch.Tensor]:
        """
        单个文本推理

        Args:
            text: 待合成文本
            speaker_audio_path: 说话人参考音频路径
            language: 语言代码
            output_path: 输出音频路径（可选）
            inference_params: 推理参数

        Returns:
            生成的音频数组和语义编码
        """
        if inference_params is None:
            inference_params = {
                'top_p': 0.8,
                'top_k': 30,
                'temperature': 0.8,
                'length_penalty': 0.0,
                'num_beams': 3,
                'repetition_penalty': 10.0,
#                'max_mel_tokens': 600
            }

        # 预处理文本
        text_tokens = self._preprocess_text(text, language)

        # 提取说话人嵌入
        auto_conditioning, cond_scode = self._extract_speaker_embedding(speaker_audio_path)

        # GPT推理
        with torch.no_grad():
            codes = self.gpt.inference_speech(
                auto_conditioning, text_tokens,
                cond_mel_lengths=torch.tensor([auto_conditioning.shape[-1]], device=text_tokens.device),
                do_sample=True,
                **inference_params
            )

        # 处理生成的编码
        for code in codes:
            if 8193 not in code:
                code_lens = len(code)
            else:
                len_ = (code == 8193).nonzero(as_tuple=False)[0] + 1
                code_lens = len_ - 1

        codes = codes[:, :code_lens]

        # 语义到声学转换
        scode_infer = codes
        combine_semantic_code = torch.cat([cond_scode, scode_infer], dim=-1)
        recovered_audio = self.maskgct_pipeline.s2a_inference(
            prompt_speech_path=speaker_audio_path,
            combine_semantic_code=combine_semantic_code
        )

        # 保存音频（如果指��了输出路径）
        if output_path:
            sf.write(output_path, recovered_audio[:-480], 24000)

        return recovered_audio[:-480], codes


class BatchInferenceRunner:
    """批量推理运行器"""

    def __init__(self, engine: TTSInferenceEngine):
        self.engine = engine

    def _download_audio(self, url: str, output_path: str) -> bool:
        """
        从URL下载音频文件

        Args:
            url: 音频文件URL
            output_path: 本地保存路径

        Returns:
            是否下载成功
        """
        try:
            print(f"正在下载音频: {url}")
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()

            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            print(f"音频下载完成: {output_path}")
            return True

        except Exception as e:
            print(f"下载音频失败 {url}: {str(e)}")
            return False

    def _format_id_filename(self, id_num: int) -> str:
        """
        格式化ID为5位数字的文件名

        Args:
            id_num: ID数字

        Returns:
            格式化后的文件名（不含扩展名）
        """
        return f"{id_num:05d}"

    def run_batch_inference(self,
                           text_config_path: str,
                           audio_config_path: str,
                           output_dir: str,
                           prompt_cache_dir: str = "prompt_cache",
                           language: str = "zh",
                           inference_params: Dict = None):
        """
        批量推理

        Args:
            text_config_path: 文本配置JSON文件路径
            audio_config_path: 音频配置JSON文件路径
            output_dir: 输出目录
            prompt_cache_dir: prompt音频缓存目录
            language: 语言代码
            inference_params: 推理参数
        """
        # 加载配置文件
        with open(text_config_path, 'r', encoding='utf-8') as f:
            text_config = json.load(f)

        with open(audio_config_path, 'r', encoding='utf-8') as f:
            audio_config = json.load(f)

        # 创建输出目录和缓存目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(prompt_cache_dir, exist_ok=True)

        # 将配置转换为字典，以ID为键
        text_dict = {item['id']: item for item in text_config}
        audio_dict = {item['id']: item for item in audio_config}

        # 批量处理
        results = {}

        for item_id in text_dict.keys():
            if item_id not in audio_dict:
                print(f"警告: ID {item_id} 在音频配置中未找到，跳过")
                continue

            text_info = text_dict[item_id]
            audio_info = audio_dict[item_id]

            target_text = text_info.get('target_text', '')
            audio_url = audio_info.get('prompt_denoise_wav', '')

            if not target_text or not audio_url:
                print(f"警告: ID {item_id} 文本或音频URL为空，跳过")
                continue

            # 生成文件名
            filename = self._format_id_filename(item_id)

            # 下载prompt音频
            prompt_audio_path = os.path.join(prompt_cache_dir, f"{filename}.wav")
            if not os.path.exists(prompt_audio_path):
                if not self._download_audio(audio_url, prompt_audio_path):
                    results[item_id] = {
                        'status': 'error',
                        'error': '音频下载失败',
                        'text': target_text,
                        'audio_url': audio_url
                    }
                    continue
            else:
                print(f"使用缓存的音频文件: {prompt_audio_path}")

            # 输出路径
            output_path = os.path.join(output_dir, f"{filename}.wav")

            try:
                print(f"处理 ID {item_id}: {target_text[:50]}...")

                # 执行推理
                audio, codes = self.engine.infer_single(
                    text=target_text,
                    speaker_audio_path=prompt_audio_path,
                    language=language,
                    output_path=output_path,
                    inference_params=inference_params
                )

                results[item_id] = {
                    'status': 'success',
                    'output_path': output_path,
                    'text': target_text,
                    'audio_url': audio_url,
                    'prompt_audio_path': prompt_audio_path
                }

                print(f"完成 ID {item_id} -> {output_path}")

            except Exception as e:
                print(f"错误处理 ID {item_id}: {str(e)}")
                results[item_id] = {
                    'status': 'error',
                    'error': str(e),
                    'text': target_text,
                    'audio_url': audio_url
                }

        # 保存结果摘要
        results_path = os.path.join(output_dir, 'batch_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"批量推理完成，结果保存到: {results_path}")
        return results


def get_args():
    parser = argparse.ArgumentParser(description='批量TTS推理引擎')
    parser.add_argument('--gpt_path', type=str, required=True, help='GPT模型路径')
    parser.add_argument('--text_config', type=str, required=True, help='文本配置JSON文件')
    parser.add_argument('--audio_config', type=str, required=True, help='音频配置JSON文件')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--prompt_cache_dir', type=str, default='prompt_cache', help='prompt音频缓存目录')
    parser.add_argument('--language', type=str, default='zh', help='语言代码')
    parser.add_argument('--model_dir', type=str, default='202502', help='模型目录')
    parser.add_argument('--config', type=str, default='config_scode_gpt.yaml', help='配置文件')

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()

    # 初始化推理引擎
    print("初始化TTS推理引擎...")
    engine = TTSInferenceEngine(
        gpt_path=args.gpt_path,
        model_dir=args.model_dir,
        config=args.config
    )

    # 创建批量推理运行器
    batch_runner = BatchInferenceRunner(engine)

    # 执行批量推理
    print("开始批量推理...")
    results = batch_runner.run_batch_inference(
        text_config_path=args.text_config,
        audio_config_path=args.audio_config,
        output_dir=args.output_dir,
        prompt_cache_dir=args.prompt_cache_dir,
        language=args.language
    )

    # 输出统计信息
    total = len(results)
    success = len([r for r in results.values() if r['status'] == 'success'])
    print(f"批量推理完成: {success}/{total} 成功")
