import os
import numpy as np

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

inference_pipeline = pipeline(
    task=Tasks.emotion_recognition,
    model="iic/emotion2vec_plus_large")

# rec_result = inference_pipeline('https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav', granularity="utterance", extract_embedding=True)

g = open('filelists/val.label', 'w')

with open('filelists/val.list') as f:
    lines = f.readlines()
    for line in lines:
        cs = line.strip().split('|')
        utt = cs[0]
        wav_path = cs[1]
        spk = cs[2]

        out_path = '/speechfs01/users/siyi/emolabels/utterance/{}/{}.npy'.format(spk, utt)
        if os.path.exists(out_path):
            continue

        if not os.path.exists(wav_path):
            continue

        cmd = 'sox {} -r 16000 tmp.wav'.format(wav_path)
        os.system(cmd)
        rec_result = inference_pipeline('tmp.wav', granularity="utterance", extract_embedding=True)
        labels = rec_result[0]['labels']
        scores = rec_result[0]['scores']
        max_index = scores.index(max(scores))
        max_label = labels[max_index]

        labels = ' '.join(labels)
        scores = [str(e) for e in scores]
        scores = ' '.join(scores)

        res = '{}|{}|{}|{}|{}'.format(utt, wav_path, labels, scores, max_label)

        cmd = 'rm tmp.wav'
        os.system(cmd)

        g.write(res + '\n')
