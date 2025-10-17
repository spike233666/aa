import sys
# startts_root = '/speechfs02/users/liyunpei/startts/'
# if startts_root not in sys.path:
#     sys.path.append(startts_root)

from omegaconf import OmegaConf
from pathlib import Path
import math
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from dataset_scode import GptTTSCollator, GptTTSDataset
from model_scode import UnifiedVoice

from huggingface_hub import hf_hub_download
import json5
from transformers import SeamlessM4TFeatureExtractor
import safetensors
from startts.egs2.emo.maskgct_utils import build_semantic_model, build_semantic_codec, load_config 

from startts.vqvae.xtts_dvae import DiscreteVAE

from torch.utils.data import DataLoader
from torch.optim import AdamW
from accelerate import Accelerator
from startts.utils.utils import get_logger, summarize, get_grad_norm
from startts.utils.lr_scheduler import CosineLRScheduler
from startts.utils.checkpoint import load_checkpoint, save_checkpoint
import argparse
import logging

logging.getLogger("numba").setLevel(logging.WARNING)


print(f"torch.backends.cuda.matmul.allow_tf32: {torch.backends.cuda.matmul.allow_tf32}")
print(f"torch.backends.cudnn.allow_tf32: {torch.backends.cudnn.allow_tf32}")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True  # If encontered training problem,please try to disable TF32.
#torch.set_float32_matmul_precision("medium")
torch.backends.cuda.sdp_kernel("flash")
torch.backends.cuda.enable_flash_sdp(True)
#torch.backends.cuda.enable_mem_efficient_sdp(True)  # Not available if torch version is lower than 2.0
torch.backends.cuda.enable_math_sdp(True)
#torch.backends.cudnn.benchmark = True

logging.getLogger("numba").setLevel(logging.WARNING)


num_warmup_step = 1000
total_training_steps = 100000
final_lr_ratio = 0.1


class Trainer(object):
    def __init__(self, args):
        self.cfg = OmegaConf.load(args.config)
        self.train_dataset = GptTTSDataset(self.cfg, self.cfg.dataset['training_files'], is_eval=False)
        self.eval_dataset = GptTTSDataset(self.cfg, self.cfg.dataset['validation_files'], is_eval=True)
        self.train_dataloader = DataLoader(self.train_dataset, **self.cfg.dataloader, collate_fn=GptTTSCollator(self.cfg))
        self.eval_dataloader = DataLoader(self.eval_dataset, **self.cfg.dataloader_eval, collate_fn=GptTTSCollator(self.cfg))
        self.train_steps = self.cfg.train['train_steps']
        self.eval_interval = self.cfg.train['eval_interval']
        self.save_interval = self.cfg.train['save_interval'] if 'save_interval' in self.cfg.train else None
        self.log_interval = self.cfg.train['log_interval']
        self.num_epochs = self.cfg.train['epochs']
        self.batch_size = self.cfg.dataloader['batch_size']
        self.accum_grad = self.cfg.train['accum_grad']
        self.lr = self.cfg.train['lr']
        self.weight_decay = self.cfg.train['weight_decay']
        self.precision = self.cfg.train['precision']
        # ['no', 'fp8', 'fp16', 'bf16']
        precision = self.precision
        if self.precision == "fp32":
            precision = "no"
        print(">> training precision:", precision)
        downcast_bf16 = False
        if self.precision == "bf16":
            downcast_bf16 = True

        self.cv_loss = 0.
        self.global_step = 0
        self.start_epoch = 0
        infos = {}
        self.gpt = UnifiedVoice(**self.cfg.gpt)
        try:
            if 'checkpoint' in self.cfg.train:
                model_pth = self.cfg.train['checkpoint']
                infos = load_checkpoint(self.gpt, model_pth)
                print(">> GPT weights restored from checkpoint:", model_pth)
        except:
            if 'checkpoint' in self.cfg.train:
                model_pth = self.cfg.train['checkpoint']
                checkpoint_dict = torch.load(model_pth, map_location='cuda' if torch.cuda.is_available() else 'cpu')
                if 'model' in checkpoint_dict:
                    checkpoint_dict = checkpoint_dict['model']
                for key in checkpoint_dict:
                    if key in self.gpt.state_dict() and checkpoint_dict[key].shape != self.gpt.state_dict()[key].shape:
                        print('--------: ', key, checkpoint_dict[key].shape, self.gpt.state_dict()[key].shape)
                        checkpoint_dict[key] = self.gpt.state_dict()[key]
                self.gpt.load_state_dict(checkpoint_dict, strict=False)
                print(">> GPT weights restored from checkpoint:", model_pth)

        self.start_epoch = infos.get('epoch', 0)
        self.global_step = infos.get('step', 0)
        if 'step' in self.cfg.train:
            self.global_step = self.cfg.train['step']
        if 'start_epoch' in self.cfg.train:
            self.start_epoch = self.cfg.train['start_epoch']

        ## load vqvae model ##
        # self.dvae = DiscreteVAE(**self.cfg['vqvae'])
        # dvae_path = self.cfg.dvae_checkpoint
        # load_checkpoint(self.dvae, dvae_path)
        # self.dvae.eval()
        # maskgct_cfg_path = "/speechfs03/users/siyi/Amphion/models/tts/maskgct/config/maskgct.json"
        maskgct_cfg_path = "202502/maskgct/config/maskgct.json"
        maskgct_cfg = load_config(maskgct_cfg_path)

        self.extract_features = SeamlessM4TFeatureExtractor.from_pretrained(
            "facebook/w2v-bert-2.0"
            )
        # self.semantic_model, self.semantic_mean, self.semantic_std = build_semantic_model('/speechfs03/users/siyi/Amphion/models/tts/maskgct/ckpt/wav2vec2bert_stats.pt')
        self.semantic_model, self.semantic_mean, self.semantic_std = build_semantic_model('202502/maskgct/ckpt/wav2vec2bert_stats.pt')

        semantic_codec = build_semantic_codec(maskgct_cfg.model.semantic_codec)
        # download semantic codec ckpt
        semantic_code_ckpt = hf_hub_download(
            "amphion/MaskGCT", filename="semantic_codec/model.safetensors"
        )
        print('>> semantic_code_ckpt: ', semantic_code_ckpt)
        # load semantic codec
        safetensors.torch.load_model(semantic_codec, semantic_code_ckpt)
        self.semantic_codec = semantic_codec


        self.accelerator = Accelerator(mixed_precision=precision, split_batches=True)
        self.model_dir = Path(args.model)
        if self.accelerator.is_main_process:
            self.model_dir.mkdir(exist_ok=True, parents=True)
        self.logger = get_logger(self.model_dir)

        # self.optimizer = AdamW(self.gpt.parameters(), lr=self.lr, betas=(0.9, 0.96), weight_decay=self.weight_decay)
        for name, p in self.gpt.named_parameters():
            if name.startswith('conditioning_encoder') or name.startswith('perceiver_encoder'):
                p.requires_grad = False

        self.optimizer = AdamW(filter(lambda p: p.requires_grad, self.gpt.parameters()), lr=self.lr, betas=(0.9, 0.96), weight_decay=self.weight_decay)
        global total_training_steps
        total_batches = len(self.train_dataloader)
        total_training_steps = total_batches*self.num_epochs/self.accum_grad
        print(f">> total training epoch: {self.num_epochs}, batches per epoch: {total_batches}, steps: {total_training_steps}")
        global final_lr_ratio
        global num_warmup_step
        if 'min_lr' in self.cfg.train:
            self.min_lr = self.cfg.train['min_lr']
            num_warmup_step = self.cfg.train['warmup_steps']
            final_lr_ratio = self.min_lr / self.lr

        self.scheduler = CosineLRScheduler(self.optimizer, warmup_steps=num_warmup_step, total_steps=total_training_steps, lr_min_ratio=final_lr_ratio)
        self.scheduler.set_step(self.global_step)
        self.gpt, self.semantic_model, self.semantic_codec, self.train_dataloader, self.eval_dataloader, self.optimizer, self.scheduler \
            = self.accelerator.prepare(self.gpt, self.semantic_model, self.semantic_codec, self.train_dataloader, self.eval_dataloader, self.optimizer, self.scheduler)

        self.mel_loss_weight = self.cfg.train['mel_weight']
        self.text_loss_weight = self.cfg.train['text_weight']
        self.grad_clip = self.cfg.train['grad_clip']
        if self.grad_clip <= 0:
            self.grad_clip = 50

    @torch.no_grad()
    def get_emb(self, input_features, attention_mask):
        vq_emb = self.semantic_model(
            input_features=input_features,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        feat = vq_emb.hidden_states[17]  # (B, T, C)
        feat = (feat - self.semantic_mean.to(feat)) / self.semantic_std.to(feat)
        return feat


    def eval(self):
        model = self.accelerator.unwrap_model(self.gpt)
        device = self.accelerator.device
        model.eval()
        text_losses = mel_losses = total_losses = 0.
        num_samples = 0
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.eval_dataloader):
                if batch is None:
                    continue
                inputs = self.extract_features(batch['wavs'], sampling_rate=16000, return_tensors="pt")
                input_features = inputs["input_features"].to(device)
                attention_mask = inputs["attention_mask"].to(device)

                inputs = self.extract_features(batch['cond_wavs'], sampling_rate=16000, return_tensors="pt")
                cond_input_features = inputs["input_features"].to(device)
                cond_attention_mask = inputs["attention_mask"].to(device)

                input_data = [batch['padded_text'], batch['text_lengths']]
                input_data = [d.to(device) for d in input_data]
                # extract_cond_emb
                cond_emb = self.get_emb(cond_input_features, cond_attention_mask)
                cond_mel_lengths = cond_attention_mask.sum(-1)
                # extract_semantic_code
                feat = self.get_emb(input_features, attention_mask)
                semantic_code, _ = self.semantic_codec.quantize(feat)  # (B, T)
                mel_codes_lengths = attention_mask.sum(-1)
                if feat.shape[1] > torch.max(mel_codes_lengths):
                    t = feat.shape[1] - torch.max(mel_codes_lengths)
                    feat = feat[:, :-t, :]
                    semantic_code = semantic_code[:, :-t]

                loss_text, loss_mel, mel_logits, _, _ = model(cond_emb, *input_data, semantic_code, mel_codes_lengths, feat, cond_mel_lengths=cond_mel_lengths, emo_cond_mel_lengths=mel_codes_lengths, use_speed=batch['use_speed'].to(device))
                num_sample = input_data[0].shape[0]
                #self.logger.info([loss_text, loss_mel])
                text_losses += loss_text * num_sample
                mel_losses += loss_mel * num_sample
                num_samples += num_sample

        model.train()
        text_losses /= num_samples
        mel_losses /= num_samples
        total_losses = text_losses * self.text_loss_weight + mel_losses * self.mel_loss_weight
        return [total_losses, text_losses, mel_losses]

    def train(self):
        accelerator = self.accelerator
        device = accelerator.device
        if isinstance(self.semantic_codec, torch.nn.parallel.DistributedDataParallel):
            self.semantic_codec = self.semantic_codec.module

        if accelerator.is_main_process:
            self.logger.info(self.cfg)
            writer = SummaryWriter(log_dir=self.model_dir)
            num_params = sum(p.numel() for p in self.gpt.parameters())
            print(self.gpt)
            print('the number of gpt model parameters: {:,d}'.format(num_params))

            self.logger.info("Initial Evaluating ...")
            losses = self.eval()
            lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info([x.item() for x in losses] + [self.global_step, lr])
            #self.save_checkpoint(self.model_dir.joinpath(f"init.pth"), lr, self.start_epoch, self.global_step)

        for epoch in range(self.start_epoch, self.num_epochs):
            text_losses = mel_losses = total_losses = 0.
            emo_losses = 0.
            spk_losses = 0.
            for batch_idx, batch in enumerate(self.train_dataloader):
                if batch is None:
                    continue

                input_data = [batch['padded_text'], batch['text_lengths']]
                input_data = [d.to(device) for d in input_data]

                with torch.no_grad():
                    inputs = self.extract_features(batch['wavs'], sampling_rate=16000, return_tensors="pt")
                    input_features = inputs["input_features"].to(device)
                    attention_mask = inputs["attention_mask"].to(device)

                    inputs = self.extract_features(batch['cond_wavs'], sampling_rate=16000, return_tensors="pt")
                    cond_input_features = inputs["input_features"].to(device)
                    cond_attention_mask = inputs["attention_mask"].to(device)

                    # get vqvae codes from raw mel
                    # extract_cond_emb
                    cond_emb = self.get_emb(cond_input_features, cond_attention_mask)
                    cond_mel_lengths = cond_attention_mask.sum(-1)
                    # extract_semantic_code
                    feat = self.get_emb(input_features, attention_mask)
                    semantic_code, _ = self.semantic_codec.quantize(feat)  # (B, T)
                    mel_codes_lengths = attention_mask.sum(-1)
                    if feat.shape[1] > torch.max(mel_codes_lengths):
                        t = feat.shape[1] - torch.max(mel_codes_lengths)
                        feat = feat[:, :-t, :]
                        semantic_code = semantic_code[:, :-t]

                    emo_inputs = self.extract_features(batch['emo_wavs'], sampling_rate=16000, return_tensors="pt")
                    emo_input_features = emo_inputs["input_features"].to(device)
                    emo_attention_mask = emo_inputs["attention_mask"].to(device)
                    emo_feat = self.get_emb(emo_input_features, emo_attention_mask)
                    emo_lengths = emo_attention_mask.sum(-1)

                with accelerator.autocast():
                    total_step = 20000
                    lambda_value = 2. / (1 + math.exp(-10. * self.global_step / total_step)) - 1

                    loss_text, loss_mel, mel_logits, emo_vec_syn, spk_logits = self.gpt(cond_emb, *input_data, semantic_code, mel_codes_lengths, emo_feat, cond_mel_lengths=cond_mel_lengths, emo_cond_mel_lengths=emo_lengths, use_speed=batch['use_speed'].to(device), lambda_value=lambda_value)
                    emo_vec = batch['emo_vec'].to(device)
                    loss_emo = torch.nn.MSELoss()(emo_vec_syn, emo_vec)

                    spk_id = batch['spkid'].to(device)
                    loss_spk = F.cross_entropy(spk_logits, spk_id)
                    loss = loss_text * self.text_loss_weight + loss_mel * self.mel_loss_weight + 0.02 * loss_emo + 0.02 * loss_spk
                    loss = loss / self.accum_grad
                accelerator.backward(loss)
                total_losses += loss
                text_losses += loss_text / self.accum_grad
                mel_losses += loss_mel / self.accum_grad
                emo_losses += loss_emo / self.accum_grad
                spk_losses += loss_spk / self.accum_grad

                if batch_idx % self.accum_grad != 0:
                    continue

                grad_norm = get_grad_norm(self.gpt)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(self.gpt.parameters(), self.grad_clip)
                accelerator.wait_for_everyone()
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.scheduler.step()
                accelerator.wait_for_everyone()

                if self.global_step % self.log_interval == 0:
                    #logging.warning(f"batch size: {input_data[3].shape}")
                    lr = self.optimizer.param_groups[0]["lr"]
                    losses = [total_losses, text_losses, mel_losses, emo_losses, spk_losses]
                    self.logger.info("Train Epoch: {} [{:.0f}%]".format(
                        epoch, 100.0 * batch_idx / len(self.train_dataloader)
                    ))
                    self.logger.info([x.item() for x in losses] + [self.global_step, lr, lambda_value])

                if accelerator.is_main_process and batch_idx > 0 and self.save_interval is not None \
                        and self.global_step % self.save_interval == 0:
                    self.logger.info("Saving checkpoint ...")
                    unwrapped_model = self.accelerator.unwrap_model(self.gpt)
                    model_pth = str(self.model_dir.joinpath(f"checkpoint_{self.global_step}.pth"))
                    save_checkpoint(
                        unwrapped_model, model_pth, {
                            'epoch': epoch,
                            'lr': lr,
                            'cv_loss': self.cv_loss,
                            'step': self.global_step
                        })

                if accelerator.is_main_process and self.global_step % self.eval_interval == 0:
                    self.logger.info("Evaluating ...")
                    losses = self.eval()
                    self.cv_loss = losses[0].item()
                    self.logger.info([x.item() for x in losses])
                    # self.save_checkpoint(self.model_dir.joinpath(f"checkpoint_{self.global_step}.pth"), lr, epoch, self.global_step)
                    scalar_dict = {"loss": total_losses,
                                    "loss_text": text_losses,
                                    "loss_mel": mel_losses,
                                    "loss_emo": emo_losses,
                                    "loss_sok": spk_losses,
                                    "loss/grad": grad_norm}
                    summarize(
                        writer=writer,
                        global_step=self.global_step,
                        scalars=scalar_dict
                    )
                text_losses = mel_losses = total_losses = 0.
                emo_losses = 0.
                spk_losses = 0.
                self.global_step += 1
            # one epoch training finish
            if accelerator.is_main_process and epoch % 1 == 0:
                self.logger.info(f"Evaluating Epoch: {epoch}")
                losses = self.eval()
                lr = self.optimizer.param_groups[0]["lr"]
                self.logger.info([x.item() for x in losses] + [self.global_step, lr])
                self.cv_loss = losses[0].item()
                unwrapped_model = self.accelerator.unwrap_model(self.gpt)
                model_pth = str(self.model_dir.joinpath(f"epoch_{epoch}.pth"))
                save_checkpoint(
                    unwrapped_model, model_pth, {
                        'epoch': epoch,
                        'lr': lr,
                        'cv_loss': self.cv_loss,
                        'step': self.global_step
                    })

        accelerator.print('training complete')
        accelerator.end_training()


def get_args():
    parser = argparse.ArgumentParser(description='train gpt')
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default='config_scode_gpt.yaml',
        help='config file',
        # required=True,
    )

    parser.add_argument(
        "-m",
        "--model",
        type=str,
        help="experiment base directory",
        default='exp',
        # required=True,
    )
    # args = parser.parse_args()
    args, _ = parser.parse_known_args()

    return args


if __name__ == '__main__':
    args = get_args()
    print(args)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trainer = Trainer(args)

    trainer.train()
