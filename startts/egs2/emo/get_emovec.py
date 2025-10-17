import os
import numpy as np
import argparse

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks



def get_args():
    parser = argparse.ArgumentParser(description='train gpt')
    parser.add_argument(
        "-f",
        "--file_path",
        type=str,
        default='filelists/val.list',
        required=True,
    )

    parser.add_argument(
        "-o",
        "--output_path",
        type=str,
        help="emovec output directory",
        default='/speechfs03/users/siyi/store/emovecs/utterance/',
    )
    args, _ = parser.parse_known_args()

    return args


if __name__ == '__main__':
    args = get_args()
    print(args)
    output_path = args.output_path

    inference_pipeline = pipeline(
        task=Tasks.emotion_recognition,
        model="iic/emotion2vec_plus_large")

    with open(args.file_path) as f:
        lines = f.readlines()
        for line in lines:
            cs = line.strip().split('|')
            utt = cs[0]
            wav_path = cs[1]
            spk = cs[2]

            out_path = '{}/{}/{}.npy'.format(output_path, spk, utt)
            if os.path.exists(out_path):
                continue

            if not os.path.exists(wav_path):
                continue

            cmd = 'sox {} -r 16000 tmp.wav'.format(wav_path)
            os.system(cmd)
            rec_result = inference_pipeline('tmp.wav', granularity="utterance", extract_embedding=True)
            print(rec_result)
            feats = rec_result[0]['feats']
            cmd = 'rm tmp.wav'
            os.system(cmd)

            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            np.save(out_path, feats)
