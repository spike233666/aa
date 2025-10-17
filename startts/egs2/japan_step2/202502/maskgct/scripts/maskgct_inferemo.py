# Copyright (c) 2024 Amphion.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from models.tts.maskgct.maskgct_utils import *
from huggingface_hub import hf_hub_download
import safetensors
import soundfile as sf
import random

if __name__ == "__main__":

    # build model
    device = torch.device("cuda:0")
    cfg_path = "./models/tts/maskgct/config/maskgct.json"
    cfg = load_config(cfg_path)
    # 1. build semantic model (w2v-bert-2.0)
    semantic_model, semantic_mean, semantic_std = build_semantic_model(device)
    # 2. build semantic codec
    semantic_codec = build_semantic_codec(cfg.model.semantic_codec, device)
    # 3. build acoustic codec
    codec_encoder, codec_decoder = build_acoustic_codec(
        cfg.model.acoustic_codec, device
    )
    # 4. build t2s model
    t2s_model = build_t2s_model(cfg.model.t2s_model, device)
    # 5. build s2a model
    s2a_model_1layer = build_s2a_model(cfg.model.s2a_model.s2a_1layer, device)
    s2a_model_full = build_s2a_model(cfg.model.s2a_model.s2a_full, device)

    # download checkpoint
    # download semantic codec ckpt
    semantic_code_ckpt = hf_hub_download(
        "amphion/MaskGCT", filename="semantic_codec/model.safetensors"
    )
    # download acoustic codec ckpt
    codec_encoder_ckpt = hf_hub_download(
        "amphion/MaskGCT", filename="acoustic_codec/model.safetensors"
    )
    codec_decoder_ckpt = hf_hub_download(
        "amphion/MaskGCT", filename="acoustic_codec/model_1.safetensors"
    )
    # download t2s model ckpt
    '''
    t2s_model_ckpt = hf_hub_download(
        "amphion/MaskGCT", filename="t2s_model/model.safetensors"
    )
    '''
    t2s_model_ckpt = 'exp/t2snewT2S_epoch199.pt'
    # download s2a model ckpt
    s2a_1layer_ckpt = hf_hub_download(
        "amphion/MaskGCT", filename="s2a_model/s2a_model_1layer/model.safetensors"
    )
    s2a_full_ckpt = hf_hub_download(
        "amphion/MaskGCT", filename="s2a_model/s2a_model_full/model.safetensors"
    )

    # load semantic codec
    safetensors.torch.load_model(semantic_codec, semantic_code_ckpt)
    # load acoustic codec
    safetensors.torch.load_model(codec_encoder, codec_encoder_ckpt)
    safetensors.torch.load_model(codec_decoder, codec_decoder_ckpt)
    # load t2s model
    ckpt_type = t2s_model_ckpt.split(".")[-1]
    if ckpt_type == "safetensors":
        safetensors.torch.load_model(t2s_model, t2s_model_ckpt)
    else:
        checkpoint = torch.load(t2s_model_ckpt, map_location=device, weights_only=True)
        t2s_model.load_state_dict(checkpoint['model'])
    # load s2a model
    safetensors.torch.load_model(s2a_model_1layer, s2a_1layer_ckpt)
    safetensors.torch.load_model(s2a_model_full, s2a_full_ckpt)


    emo2txt = {}
    with open('/speechfs01/users/ivyi/filelists/responses.list') as f:
        lines = f.readlines()
        for line in lines:
            cs = line.strip().split('|')
            emo = cs[2]
            txt = cs[3]

            if emo == "neutral":
                emo = 'speak'

            if emo in emo2txt:
                emo2txt[emo].append(txt)
            else:
                emo2txt[emo] = [txt]

    # inference
    g = open('output/meta.txt', 'w')
    with open('/speechfs03/users/siyi/data/unpurchased_data/train.list') as f:
        lines = f.readlines()
        for line in lines:
            utt, wav_path, spk, _, emo, text = line.strip().split('|')
            cs = line.strip().split('|')

            prompt_wav_path = wav_path
            prompt_text = text
            txts = []

            if emo in ['angry']:
                txts = emo2txt['angry']
            elif emo in ['disgust', 'fatigue', 'fear', 'hate', 'sad', 'sorry', 'serious', 'worry']:
                txts = emo2txt['sad']
            elif emo in ['happy', 'surprise']:
                txts = emo2txt['happy']
            elif emo in ['live', 'slow', 'speak', 'whisper']:
                txts = emo2txt['speak']

            assert len(txts) > 0
            collect_txt = random.sample(txts, min(len(txts), 1))

            for index, target_text in enumerate(collect_txt):
                # Specify the target duration (in seconds). If target_len = None, we use a simple rule to predict the target duration.
                target_len = None
                maskgct_inference_pipeline = MaskGCT_Inference_Pipeline(
                    semantic_model,
                    semantic_codec,
                    codec_encoder,
                    codec_decoder,
                    t2s_model,
                    s2a_model_1layer,
                    s2a_model_full,
                    semantic_mean,
                    semantic_std,
                    device,
                )

                recovered_audio = maskgct_inference_pipeline.maskgct_inference(
                    prompt_wav_path, prompt_text, target_text, "zh", "zh", target_len=target_len
                )

                save_path = "output/{}_{}.wav".format(utt, str(index).zfill(6))
                sf.write(save_path, recovered_audio, 24000)

                cs[0] = "{}_{}".format(utt, str(index).zfill(6))
                g.write('|'.join(cs) + '|' + target_text + '\n')
                g.flush()
