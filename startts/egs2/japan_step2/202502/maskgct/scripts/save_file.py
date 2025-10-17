import os
import torch
from safetensors.torch import save_file

model_type = "t2s_model"
ckptDir = f"./ckpt/MaskGCT/{model_type}/"

checkpoints = [f for f in os.listdir(ckptDir) if f.endswith('.pt')]
if checkpoints:
    ckpt_path = sorted(checkpoints, key=lambda x: os.path.getmtime( os.path.join(ckptDir,x )))[-1]
else:
    ckpt_path = "origmodel.safetensors"
ckpt_path = os.path.join(ckptDir, ckpt_path)
print(ckpt_path)
checkpoint = torch.load(ckpt_path, map_location='cpu')
# Assuming the checkpoint contains a 'state_dict'
state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
# Save the state dictionary to .safetensors format
save_file(state_dict, ckptDir + 'model.safetensors')
