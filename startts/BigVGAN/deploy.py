import torch
import argparse
import os
import json

from env import AttrDict
from models import BigVGAN as Generator


h = None
device = None
torch.backends.cudnn.benchmark = False

def load_checkpoint(filepath, device):
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(filepath, map_location=device)
    print("Complete.")
    return checkpoint_dict


def deploy(a, h):
    generator = Generator(h).to(device)

    state_dict_g = load_checkpoint(a.checkpoint_file, device)
    generator.load_state_dict(state_dict_g['generator'])

    generator.eval()
    generator.remove_weight_norm()

    gpt_latent = torch.randn(2, 30, 1024).to(device)
    mel_ref = torch.randn(2, 50, 100).to(device)

    with torch.no_grad():
        model = torch.jit.script(generator)
        # a, b = torch.jit.trace(generator, (gpt_latent, mel_ref))


def main():
    print('Initializing Inference Process..')

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_file', default='basemodel/g_00145000')
    a = parser.parse_args()

    config_file = os.path.join(os.path.split(a.checkpoint_file)[0], 'config.json')
    with open(config_file) as f:
        data = f.read()

    global h
    json_config = json.loads(data)
    h = AttrDict(json_config)

    torch.manual_seed(h.seed)
    global device
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    deploy(a, h)


if __name__ == '__main__':
    main()

