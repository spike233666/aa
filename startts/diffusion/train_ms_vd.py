"""
use vae embedding train diffusion"
"""
import os
#os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['TORCH_USE_CUDA_DSA'] = '1'
from omegaconf import OmegaConf
import copy
import math

import torch
import torchaudio
import torch.nn as nn
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torch.optim import AdamW
from accelerate import Accelerator, DistributedDataParallelKwargs

from startts.diffusion.aa_model_vd import AA_diffusion, normalize_tacotron_mel
from startts.diffusion.dataset import DiffusionDataset, DiffusionCollator
from startts.utils.utils import summarize, get_grad_norm
from startts.utils.diffusion import get_named_beta_schedule
from startts.utils.diffusion import space_timesteps, SpacedDiffusion
from startts.utils.utils import get_logger
from startts.utils.lr_scheduler import CosineLRScheduler
from startts.utils.checkpoint import load_checkpoint, save_checkpoint
from startts.vqvae.xtts_dvae_diff import DiscreteVAE
from startts.gpt.model import UnifiedVoice
import argparse
import logging

logging.getLogger("numba").setLevel(logging.WARNING)


num_warmup_step = 1000
total_training_steps = 100000
final_lr_ratio = 0.1


class Trainer(object):
    def __init__(self, args):
        # ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        # self.accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
        self.cfg = OmegaConf.load(args.config)
        trained_diffusion_steps = 1000
        self.trained_diffusion_steps = 1000
        desired_diffusion_steps = 1000
        self.desired_diffusion_steps = 1000
        cond_free_k = 2.

        self.train_dataset = DiffusionDataset(self.cfg, self.cfg.dataset['training_files'])
        self.eval_dataset = DiffusionDataset(self.cfg, self.cfg.dataset['validation_files'])
        self.train_dataloader = DataLoader(self.train_dataset, **self.cfg.dataloader,
                                           collate_fn=DiffusionCollator())
        self.eval_dataloader = DataLoader(self.eval_dataset, **self.cfg.dataloader,
                                          collate_fn=DiffusionCollator())

        self.train_steps = self.cfg.train['train_steps']
        self.eval_interval = self.cfg.train['eval_interval']
        self.save_interval = self.cfg.train['save_interval'] if 'save_interval' in self.cfg.train else None
        self.log_interval = self.cfg.train['log_interval']
        self.num_epochs = self.cfg.train['epochs']
        self.accum_grad = self.cfg.train['accum_grad']
        self.lr = self.cfg.train['lr']
        self.precision = self.cfg.train['precision']
        # ['no', 'fp8', 'fp16', 'bf16']
        precision = self.precision
        if self.precision == "fp32":
            precision = "no"
        print(">> training precision:", precision)

        self.cv_loss = 0.
        self.global_step = 0
        self.start_epoch = 0

        self.diffuser = SpacedDiffusion(
            use_timesteps=space_timesteps(trained_diffusion_steps, [desired_diffusion_steps]),
            model_mean_type='epsilon',
            model_var_type='learned_range', loss_type='mse',
            betas=get_named_beta_schedule('linear', trained_diffusion_steps),
            conditioning_free=False, conditioning_free_k=cond_free_k)
        self.diffusion = AA_diffusion(self.cfg)
        #self.diffusion = DiffusionTts(**self.cfg['diffusion'])

        infos = {}
        if 'checkpoint' in self.cfg.train:
            model_pth = self.cfg.train['checkpoint']
            infos = load_checkpoint(self.diffusion, model_pth)
            print(">> Diffusion weights restored from checkpoint:", model_pth)
        self.start_epoch = infos.get('epoch', 0)
        self.global_step = infos.get('step', 0)
        if 'step' in self.cfg.train:
            self.global_step = self.cfg.train['step']
        if 'start_epoch' in self.cfg.train:
            self.start_epoch = self.cfg.train['start_epoch']

        ## load gpt model ##
        self.gpt = UnifiedVoice(**self.cfg.gpt)
        gpt_path = self.cfg.gpt_checkpoint
        load_checkpoint(self.gpt, gpt_path)
        self.gpt.eval()
        print(">> GPT weights restored from:", gpt_path)
        self.gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)
        self.mel_length_compression = self.gpt.mel_length_compression

        ## load vqvae model ##
        self.dvae = DiscreteVAE(**self.cfg.vqvae)
        dvae_path = self.cfg.dvae_checkpoint
        load_checkpoint(self.dvae, dvae_path)
        self.dvae.eval()
        print(">> vqvae weights restored from:", dvae_path)

        # ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        # self.accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
        self.accelerator = Accelerator(mixed_precision=precision, split_batches=True)
        self.model_dir = Path(args.model)
        if self.accelerator.is_main_process:
            self.model_dir.mkdir(exist_ok=True, parents=True)
        self.logger = get_logger(self.model_dir)

        self.optimizer = AdamW(self.diffusion.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=0.01)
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
        self.diffusion, self.train_dataloader, self.eval_dataloader, self.optimizer, self.scheduler, self.gpt, self.dvae \
            = self.accelerator.prepare(self.diffusion, self.train_dataloader, self.eval_dataloader, self.optimizer, self.scheduler, self.gpt, self.dvae)
        self.grad_clip = self.cfg.train['grad_clip']
        if self.grad_clip <= 0:
            self.grad_clip = 50
        self.top_p = .8
        self.top_k = 30
        self.temperature = 1.0
        self.autoregressive_batch_size = 1
        self.length_penalty = 0.0
        self.num_beams = 3
        self.repetition_penalty = 15.0
        self.max_mel_tokens = 600


#         self.vae_embed = nn.Linear(512, 1024)

    def eval(self):
        model = self.accelerator.unwrap_model(self.diffusion)
        device = self.accelerator.device
#         device = "cpu"
        model.eval()
        total_losses = 0.
        num_samples = 0
        with torch.no_grad():
            for batch_idx, data in enumerate(self.eval_dataloader):
                for key in data:
                    data[key] = data[key].to(device)

                padded_mel_code, sampled = self.dvae.get_codebook_indices(data['padded_mel'])
#                 print(padded_mel_code.shape, sampled.shape)
#                 exit()
                sampled = sampled.transpose(1, 2)

#                 latent = self.gpt(data['padded_mel_refer'], data['padded_text'],
#                                   data['text_lengths'], padded_mel_code,
#                                   data['wav_lens'], cond_mel_lengths=data['mel_refer_lengths'],
#                                   return_latent=True, clip_inputs=False)
#                 latent = latent.transpose(1, 2)

                # mel_recon_padded, mel_padded, mel_lengths, refer_padded, refer_lengths
                x_start = normalize_tacotron_mel(data['padded_mel'].to(device))
#                 aligned_conditioning = latent
                conditioning_latent = normalize_tacotron_mel(data['padded_mel_refer'].to(device))
                t = torch.randint(0, self.desired_diffusion_steps, (x_start.shape[0],), device=device).long().to(device)
                loss = self.diffuser.training_losses(
                    model=model,
                    x_start=x_start,
                    t=t,
                    model_kwargs={
                        "hint": padded_mel_code,
                        "refer": conditioning_latent
                    },
                )["loss"].mean()
                num_sample = padded_mel_code.shape[0]
                num_samples += num_sample
                total_losses += loss * num_sample

        model.train()
        total_losses /= num_samples
        return [total_losses]

    def train(self):
        accelerator = self.accelerator
        device = accelerator.device
#         device = "cpu"
        if isinstance(self.dvae, torch.nn.parallel.DistributedDataParallel):
            self.dvae = self.dvae.module
            self.gpt = self.gpt.module

        if accelerator.is_main_process:
            self.logger.info(self.cfg)
            writer = SummaryWriter(log_dir=self.model_dir)
            num_params = sum(p.numel() for p in self.dvae.parameters())
            print('the number of vqvae model parameters: {:,d}'.format(num_params))

            #print(self.gpt)
            num_params = sum(p.numel() for p in self.gpt.parameters())
            print('the number of gpt model parameters: {:,d}'.format(num_params))

            print(self.diffusion)
            num_params = sum(p.numel() for p in self.diffusion.parameters())
            print('the number of diffusion model parameters: {:,d}'.format(num_params))

            self.logger.info("Initial Evaluating ...")
            losses = self.eval()
            lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info([x.item() for x in losses] + [self.global_step, lr])
            #self.save_checkpoint(self.model_dir.joinpath(f"init.pth"), lr, self.start_epoch, self.global_step)

        for epoch in range(self.start_epoch, self.num_epochs):
            total_losses = 0.
            for batch_idx, data in enumerate(self.train_dataloader):
                if data is None:
                    continue

                with torch.no_grad():
                    for key in data:
                        data[key] = data[key].to(device)

                    padded_mel_code, sampled = self.dvae.get_codebook_indices(data['padded_mel'])
#                     print("!!!!!", padded_mel_code.shape, sampled.shape)
                    sampled = sampled.transpose(1, 2)

#                     latent = self.gpt(data['padded_mel_refer'], data['padded_text'],
#                                       data['text_lengths'], padded_mel_code,
#                                       data['wav_lens'], cond_mel_lengths=data['mel_refer_lengths'],
#                                       return_latent=True, clip_inputs=False)
#                     latent = latent.transpose(1, 2)

                # mel_recon_padded, mel_padded, mel_lengths, refer_padded, refer_lengths
                x_start = normalize_tacotron_mel(data['padded_mel'])
#                 aligned_conditioning = latent
                
                conditioning_latent = normalize_tacotron_mel(data['padded_mel_refer'])
                t = torch.randint(0, self.desired_diffusion_steps, (x_start.shape[0],), device=device).long().to(device)
                with self.accelerator.autocast():
                    loss = self.diffuser.training_losses(
                        model=self.diffusion,
                        x_start=x_start,
                        t=t,
                        model_kwargs={
                            "hint": padded_mel_code,
                            "refer": conditioning_latent
                        },
                    )["loss"].mean()
                    unused_params = []
                    model = self.accelerator.unwrap_model(self.diffusion)
                    unused_params.extend(list(model.refer_model.blocks.parameters()))
                    unused_params.extend(list(model.refer_model.out.parameters()))
                    unused_params.extend(list(model.refer_model.hint_converter.parameters()))
                    unused_params.extend(list(model.refer_enc.visual.proj))
                    extraneous_addition = 0
                    for p in unused_params:
                        extraneous_addition = extraneous_addition + p.mean()
                    loss = loss + 0*extraneous_addition
                    loss = loss / self.accum_grad
                accelerator.backward(loss)
                total_losses += loss

                if batch_idx % self.accum_grad != 0:
                    continue

                grad_norm = get_grad_norm(self.diffusion)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(self.diffusion.parameters(), self.grad_clip)
                accelerator.wait_for_everyone()
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.scheduler.step()
                accelerator.wait_for_everyone()

                if self.global_step % self.log_interval == 0:
                    #logging.warning(f"batch size: {input_data[3].shape}")
                    lr = self.optimizer.param_groups[0]["lr"]
                    losses = [total_losses]
                    self.logger.info("Train Epoch: {} [{:.0f}%]".format(
                        epoch, 100.0 * batch_idx / len(self.train_dataloader)
                    ))
                    self.logger.info([x.item() for x in losses] + [self.global_step, lr])

                if accelerator.is_main_process and batch_idx > 0 and self.save_interval is not None and self.global_step % self.save_interval == 0:
                    unwrapped_model = self.accelerator.unwrap_model(self.diffusion)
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
                    scalar_dict = {"loss": total_losses,
                                   "loss/grad": grad_norm}
                    summarize(
                        writer=writer,
                        global_step=self.global_step,
                        scalars=scalar_dict
                    )
                total_losses = 0.
                self.global_step += 1
            # one epoch training finish
            if accelerator.is_main_process:
                self.logger.info(f"Evaluating Epoch: {epoch}")
                losses = self.eval()
                lr = self.optimizer.param_groups[0]["lr"]
                self.logger.info([x.item() for x in losses] + [self.global_step, lr])
                self.cv_loss = losses[0].item()
                unwrapped_model = self.accelerator.unwrap_model(self.diffusion)
                model_pth = str(self.model_dir.joinpath(f"epoch_{epoch}.pth"))
                save_checkpoint(
                    unwrapped_model, model_pth, {
                        'epoch': epoch,
                        'lr': lr,
                        'cv_loss': self.cv_loss,
                        'step': self.global_step
                    })

        accelerator.print('training complete')


def get_args():
    parser = argparse.ArgumentParser(description='train gpt')
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default='./configs/config.yaml',
        help='config file',
        required=True,
    )

    parser.add_argument(
        "-m",
        "--model",
        type=str,
        help="experiment base directory",
        default='exp',
        required=True,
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
