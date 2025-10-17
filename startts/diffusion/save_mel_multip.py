from omegaconf import OmegaConf
import copy
import math
import os
import random
import torch
import torchaudio
import time
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torch.optim import AdamW
from accelerate import Accelerator, DistributedDataParallelKwargs
import concurrent.futures
import torch.nn.functional as F
import torch.utils.data
from torch import LongTensor
from tqdm import tqdm
from collections import defaultdict
from vocos import Vocos
from vocos.feature_extractors import EncodecFeatures

from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.vocoder.feature_extractors import MelSpectrogramFeatures
from startts.utils.utils import load_audio, get_prompt_slice


from startts.diffusion.aa_model import AA_diffusion, normalize_tacotron_mel, do_spectrogram_diffusion
# from startts.diffusion.dataset import DiffusionDataset, DiffusionCollator
from startts.utils.utils import summarize, get_grad_norm
from startts.utils.diffusion import get_named_beta_schedule
from startts.utils.diffusion import space_timesteps, SpacedDiffusion
from startts.utils.utils import get_logger
from startts.utils.lr_scheduler import CosineLRScheduler
from startts.utils.checkpoint import load_checkpoint, save_checkpoint
from startts.vqvae.xtts_dvae import DiscreteVAE
from startts.gpt.model import UnifiedVoice
import argparse
import logging



logging.getLogger("numba").setLevel(logging.WARNING)

num_warmup_step = 1000
total_training_steps = 100000
final_lr_ratio = 0.1

def save_result(result, filename):
    torch.save(result, filename)
    

class DiffusionDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, datafile, is_eval=False):
        if 'gpt_vocab' in cfg.dataset:
            self.tokenizer = VoiceBpeTokenizer(cfg.dataset['gpt_vocab'])
        self.datalist = []
        with open(datafile, 'r', encoding='utf8') as fin:
            for line in fin:
                self.datalist.append(line.strip())
                # key, wav_path, spkid, language, raw_text, cleand_text
                strs = line.strip().split("|")

        self.squeeze = cfg.dataset['squeeze']
        self.sample_rate = cfg.dataset['sample_rate']
        self.mel_extractor = MelSpectrogramFeatures(**cfg.dataset['mel'])
        self.is_eval = is_eval

    def __getitem__(self, index):
        try:
            # Fetch text and add start/stop tokens.
            line = self.datalist[index]
            # key, wav_path, spkid, language, raw_text, cleand_text
            # key, wav_path, spkid, language, raw_text
            strs = line.strip().split("|")

            cleand_text = strs[5]
            # [language] + cleand_text
            # cleand_text = f"[{strs[3]}] {cleand_text}"

            # print(f"cleand_text: {cleand_text}")
            seqid = self.tokenizer.encode(cleand_text)
            # print(f"seqid: {seqid}")
            text_tokens = LongTensor(seqid)
            # print(f"text_tokens.shape: {text_tokens} {len(text_tokens)}")

            key = strs[0]
            wav_path = strs[1]

            wav = load_audio(wav_path, self.sample_rate)
            if wav is None:
                print(f"Warning: {wav_path} loading error, skip!")
                return None
            mel_raw = self.mel_extractor(wav)[0]
            # print(f"mel_raw.shape: {mel_raw.shape}")

            mel_refer = get_prompt_slice(mel_raw, 400, 100, 1, self.is_eval)
            if mel_refer.shape[1] > 300:
                mel_refer = mel_refer[:, :300]

#             if mel_raw.shape[1] > 400:
#                 mel_raw = mel_raw[:, :400]
            wav_length = mel_raw.shape[1] * 256
        except:
            print(f"Warning: {wav_path} processing error, skip!")
            return None

        if text_tokens.shape[0] > 300 or mel_raw.shape[1] > 2400:
            print(f"Warning: {wav_path} text len {text_tokens.shape[0]} exceed 300 or raw mel len {mel_raw.shape[1]} exceed 2400.")
            return None

        return text_tokens, mel_raw, mel_refer, wav_length, wav_path

    def __len__(self):
        return len(self.datalist)


class DiffusionCollator:
    def __init__(self):
        pass

    def __call__(self, batch):
        batch = [x for x in batch if x is not None]
        if len(batch) == 0:
            return None
        text_lens = [len(x[0]) for x in batch]
        max_text_len = max(text_lens)

        mel_lens = [x[1].shape[1] for x in batch]
        max_mel_len = max(mel_lens)

        mel_refer_lens = [x[2].shape[1] for x in batch]
        max_mel_refer_len = max(mel_refer_lens)

        wav_lens = [x[3] for x in batch]
        max_wav_len = max(wav_lens)
        
        wav_paths = [x[4] for x in batch]

        texts = []
        mels = []
        mel_refers = []
        # This is the sequential "background" tokens that are used as padding for text tokens, as specified in the DALLE paper.
        for sample in batch:
            text_token, mel, mel_refer, wav_len, wav_path = sample
            texts.append(F.pad(text_token, (0, max_text_len-len(text_token)), value=0))
            mels.append(F.pad(mel, (0, max_mel_len-mel.shape[1]), value=0))
            mel_refers.append(F.pad(mel_refer, (0, max_mel_refer_len-mel_refer.shape[1]), value=0))

        padded_text = torch.stack(texts)
        padded_mel = torch.stack(mels)
        padded_mel_refer = torch.stack(mel_refers)
        return {
            'padded_text': padded_text,
            'text_lengths': LongTensor(text_lens),
            'padded_mel': padded_mel,
            'mel_lengths': LongTensor(mel_lens),
            'padded_mel_refer': padded_mel_refer,
            'mel_refer_lengths': LongTensor(mel_refer_lens),
            'wav_lens': LongTensor(wav_lens),
            'wav_paths': wav_paths
        }

class Trainer(object):
    def __init__(self, args):
        # ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        # self.accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
        self.cfg = OmegaConf.load(args.config)
        trained_diffusion_steps = 1000
        self.trained_diffusion_steps = 1000
        desired_diffusion_steps = 10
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
#         self.gpt.post_init_gpt2_config(use_deepspeed=False, kv_cache=False, half=False)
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
    
    def infer(self):
        model = self.accelerator.unwrap_model(self.diffusion)
        device = self.accelerator.device
        if isinstance(self.dvae, torch.nn.parallel.DistributedDataParallel):
            self.dvae = self.dvae.module
            self.gpt = self.gpt.module
        model.eval()
        
        # load vocos
        vocos_config_path = os.path.join('/DATA/jupyter/ckpt_v01/vocos-mel-24khz/config.yaml')
        vocos_model_path = os.path.join('/DATA/jupyter/ckpt_v01/vocos-mel-24khz/pytorch_model.bin')
        vocos = Vocos.from_hparams(vocos_config_path)
        vocos_state_dict = torch.load(vocos_model_path, map_location="cpu")
        if isinstance(vocos.feature_extractor, EncodecFeatures):
            encodec_parameters = {
                "feature_extractor.encodec." + key: value
                for key, value in vocos.feature_extractor.encodec.state_dict().items()
            }
            vocos_state_dict.update(encodec_parameters)
        vocos.load_state_dict(vocos_state_dict)
        
        top_p = .8
        top_k = 30
        temperature = 0.8
        autoregressive_batch_size = 1
        length_penalty = 0.0
        num_beams = 3
        repetition_penalty = 10.0
        max_mel_tokens = 600
        sampling_rate = 24000
        
        with torch.no_grad():
            t3 = time.time()
            for batch_idx, data in enumerate(self.train_dataloader):
#                 print(data)
                skip = []
                t0 = time.time()
                print("!!!!!!dataloader: ", t0-t3)
                if data is None:
                    continue
                for key in data:
                    if key != "wav_paths":
                        data[key] = data[key].to(device)
                t00 = time.time()
                padded_mel_code = self.dvae.get_codebook_indices(data['padded_mel'])
                
                codes = padded_mel_code[:, :-2]
                mel1, _ = self.dvae.decode(codes)
                wav1 = vocos.decode(mel1.detach().cpu())
                wav1 = 32767 / max(0.01, torch.max(torch.abs(wav1))) * 1.0 * wav1.detach()
                torch.clip(wav1, -32767.0, 32767.0)
#                 print(padded_mel_code)
#                 exit()
                
                latent = self.gpt(data['padded_mel_refer'], data['padded_text'],
                                  data['text_lengths'], padded_mel_code,
                                  data['wav_lens'], cond_mel_lengths=data['mel_refer_lengths'],
                                  return_latent=True, clip_inputs=False)
                latent = latent.transpose(1, 2)
# #                 print(latent.shape)
#                 exit()

#                 # mel_recon_padded, mel_padded, mel_lengths, refer_padded, refer_lengths
                diffusion_conditioning = normalize_tacotron_mel(data['padded_mel'].to(device))
                aligned_conditioning = latent
                conditioning_latent = normalize_tacotron_mel(data['padded_mel_refer'].to(device))
                t = torch.randint(0, self.desired_diffusion_steps, (diffusion_conditioning.shape[0],), device=device).long().to(device)
                upstride = self.gpt.mel_length_compression / 256
                mels = do_spectrogram_diffusion(self.diffusion, self.diffuser, latent, conditioning_latent, upstride,
                                               temperature=1.0).detach().cpu()
                
                mel_path_batch = []
                mel_result = []
                t1 = time.time()
                for i in range(mels.shape[0]):
                    wav_path = data['wav_paths'][i]
#                     print(wav_path)
                    mel_path = "/DATA/jupyter/mels/" + wav_path.split(".")[0].split("/")[-1] + ".pt"
                    mel_path_batch.append(mel_path)
#                     print(mel_path)
                    mel_len = data['mel_lengths'][i]
                    mel = mels[i, :, :mel_len]
                    mel = mel.unsqueeze(0)
                    mel_result.append(mel)
                t2 = time.time()
                # 创建一个包含8个线程的线程池
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                    # 对于每个结果和对应的文件名
                    for melcon, filepath in zip(mel_result, mel_path_batch):
                        # 使用线程池提交一个任务，该任务调用save_result函数，参数是result和filename
                        executor.submit(save_result, melcon, filepath)
                t3 = time.time()
                print("!!!!!!wav path: ", t00-t0)
                print("!!!!!!infer: ", t1-t00)
                print("!!!!!!wav list: ", t2-t1)
                print("!!!!!!io: ", t3-t2)
#                     print(mel.shape)
#                     try:
#                         if os.path.exists(mel_path):
#                             continue
#                         torch.save(mel, mel_path)
#                     except RuntimeError as e:
#                         skip.append(wav_path)
#                         print("skip this audio: ", wav_path)
                        
                    
#                     wav = vocos.decode(mel)
#                     wav = 32767 / max(0.01, torch.max(torch.abs(wav))) * 1.0 * wav.detach()
#                     torch.clip(wav, -32767.0, 32767.0)
#                     torchaudio.save(wav_path.split(".")[0]+"_"+str(i)+'gen.wav', wav.type(torch.int16), 24000)
#                     torchaudio.save(wav_path.split(".")[0]+"_"+str(i)+'rec.wav', wav1.type(torch.int16), 24000)
#                     lat = latent
                    
#                     exit()
#                 with open('/workspace/skipfile.txt', 'a') as f:
#                     for item in skip:
#                         f.write(item + '\n')
                
                """
                codes = self.gpt.inference_speech(data['padded_mel_refer'], data['padded_text'],
                                    cond_mel_lengths=torch.tensor([data['padded_mel_refer'].shape[-1]], device=data['padded_text'].device),
                                    do_sample=True,
                                    top_p=top_p,
                                    top_k=top_k,
                                    temperature=temperature,
                                    num_return_sequences=autoregressive_batch_size,
                                    length_penalty=length_penalty,
                                    num_beams=num_beams,
                                    repetition_penalty=repetition_penalty,
                                    max_generate_length=max_mel_tokens)
                print(codes)
                print(codes.shape)
                codes = codes[:, :-2]
                print(codes.shape)
#                 mel1, _ = self.dvae.decode(codes)
#                 wav1 = vocos.decode(mel1.detach().cpu())
#                 torchaudio.save('gen1.wav',wav1.detach().cpu(), 24000)
#                 wav1 = 32767 / max(0.01, torch.max(torch.abs(wav1))) * 1.0 * wav1.detach()
#                 torch.clip(wav1, -32767.0, 32767.0)
#                 wavs1.append(wav1)

                latent = self.gpt(data['padded_mel_refer'], data['padded_text'],
                             torch.tensor([data['padded_text'].shape[-1]], device=data['padded_text'].device), codes,
                             torch.tensor([codes.shape[-1] * self.gpt.mel_length_compression], device=data['padded_text'].device),
                             cond_mel_lengths=torch.tensor([data['padded_mel_refer'].shape[-1]], device=data['padded_text'].device),
                             return_latent=True, clip_inputs=False).transpose(1, 2)
                print(latent.shape)

                upstride = self.gpt.mel_length_compression / 256
                conditioning_latent = normalize_tacotron_mel(data['padded_mel_refer'].to(device))
                mels = do_spectrogram_diffusion(self.diffusion, self.diffuser, latent, conditioning_latent, upstride,
                                               temperature=1.0).detach().cpu()
                print(mels)
                for i in range(mels.shape[0]):
                    wav_path = data['wav_paths'][i]
                    print(wav_path)
                    mel_path = wav_path.split(".")[0] + ".pt"
#                     print(mel_path)
                    mel_len = data['mel_lengths'][i]
                    mel = mels[i, :, :mel_len]
                    mel = mel.unsqueeze(0)
#                     print(mel.shape)
                    torch.save(mel, mel_path)
                    wav = vocos.decode(mel)
                    wav = 32767 / max(0.01, torch.max(torch.abs(wav))) * 1.0 * wav.detach()
                    torch.clip(wav, -32767.0, 32767.0)
#                     wav = torch.cat(wavs, dim=1)
                    torchaudio.save(wav_path.split(".")[0]+'gen.wav', wav.type(torch.int16), 24000)
                    exit()
                exit()
#                 torch.save(mel, save_path)
                """
    
    def eval(self):
        model = self.accelerator.unwrap_model(self.diffusion)
        device = self.accelerator.device
        model.eval()
        total_losses = 0.
        num_samples = 0
        with torch.no_grad():
            for batch_idx, data in enumerate(self.eval_dataloader):
                
                if data is None:
                    continue
                for key in data:
                    data[key] = data[key].to(device)

                padded_mel_code = self.dvae.get_codebook_indices(data['padded_mel'])
                latent = self.gpt(data['padded_mel_refer'], data['padded_text'],
                                  data['text_lengths'], padded_mel_code,
                                  data['wav_lens'], cond_mel_lengths=data['mel_refer_lengths'],
                                  return_latent=True, clip_inputs=False)
                latent = latent.transpose(1, 2)

                # mel_recon_padded, mel_padded, mel_lengths, refer_padded, refer_lengths
                x_start = normalize_tacotron_mel(data['padded_mel'].to(device))
                aligned_conditioning = latent
                conditioning_latent = normalize_tacotron_mel(data['padded_mel_refer'].to(device))
                t = torch.randint(0, self.desired_diffusion_steps, (x_start.shape[0],), device=device).long().to(device)
                loss = self.diffuser.training_losses(
                    model=model,
                    x_start=x_start,
                    t=t,
                    model_kwargs={
                        "hint": aligned_conditioning,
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

                    padded_mel_code = self.dvae.get_codebook_indices(data['padded_mel'])
                    latent = self.gpt(data['padded_mel_refer'], data['padded_text'],
                                      data['text_lengths'], padded_mel_code,
                                      data['wav_lens'], cond_mel_lengths=data['mel_refer_lengths'],
                                      return_latent=True, clip_inputs=False)
                    latent = latent.transpose(1, 2)

                # mel_recon_padded, mel_padded, mel_lengths, refer_padded, refer_lengths
                x_start = normalize_tacotron_mel(data['padded_mel'])
                aligned_conditioning = latent
                conditioning_latent = normalize_tacotron_mel(data['padded_mel_refer'])
                t = torch.randint(0, self.desired_diffusion_steps, (x_start.shape[0],), device=device).long().to(device)
                with self.accelerator.autocast():
                    loss = self.diffuser.training_losses(
                        model=self.diffusion,
                        x_start=x_start,
                        t=t,
                        model_kwargs={
                            "hint": aligned_conditioning,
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

    trainer.infer()



