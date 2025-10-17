import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
from omegaconf import OmegaConf
import itertools
import os
import time
import argparse
import json
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DistributedSampler, DataLoader
import torch.multiprocessing as mp
from torch.distributed import init_process_group
from torch.nn.parallel import DistributedDataParallel
from env import AttrDict, build_env
from meldataset_bili import TorchMelSpectrogram, MelDataset, mel_spectrogram, get_dataset_filelist
from models_bili import Generator, MultiPeriodDiscriminator, MultiScaleDiscriminator, feature_loss, generator_loss,\
    discriminator_loss
from utils import plot_spectrogram, scan_checkpoint, load_checkpoint, save_checkpoint
from hifigan_decoder import HifiDecoder, HifiGenerator
from msf.msf_disc import Discriminators as MSFDiscriminator

from dataset import HifiGANDataset, HifiGANCollator

torch.backends.cudnn.benchmark = True


def train(rank, a, cfg):
    if cfg.num_gpus > 1:
        init_process_group(backend=cfg.dist_config['dist_backend'], init_method=cfg.dist_config['dist_url'],
                           world_size=cfg.dist_config['world_size'] * cfg.num_gpus, rank=rank)

    torch.cuda.manual_seed(cfg.seed)
    device = torch.device('cuda:{:d}'.format(rank))

    hifigan_decoder = HifiDecoder(
            input_sample_rate=cfg.model['input_sample_rate'],
            output_sample_rate=cfg.model['output_sample_rate'],
            output_hop_length=cfg.model['output_hop_length'],
            ar_mel_length_compression=cfg.model['ar_mel_length_compression'],
            decoder_input_dim=cfg.model['decoder_input_dim'],
            d_vector_dim=cfg.model['d_vector_dim'],
            cond_d_vector_in_each_upsampling_layer=cfg.model['cond_d_vector_in_each_upsampling_layer'],
        )
    generator = HifiGenerator(hifigan_decoder)
    generator = generator.to(device)
    if 0:
        state_dict_g = load_checkpoint('base_model/g_00100000', device)
        for key in state_dict_g['generator']:
            if key in generator.state_dict() and state_dict_g['generator'][key].shape != generator.state_dict()[key].shape:
                print(key)
                state_dict_g['generator'][key] = generator.state_dict()[key]
        generator.load_state_dict(state_dict_g['generator'], strict=False)

    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)
    msfd = MSFDiscriminator(stacks=4, channels=64, kernel_size=9, frequency_ranges=[[0, 40], [20, 60], [40, 80]]).to(device)
    if 0:
        state_dict_do = load_checkpoint('base_model/do_00100000', device)
        mpd.load_state_dict(state_dict_do['mpd'])
        msd.load_state_dict(state_dict_do['msd'])
        if 'msfd' in state_dict_do:
            msfd.load_state_dict(state_dict_do['msfd'])

    if rank == 0:
        # print(generator)
        os.makedirs(a.checkpoint_path, exist_ok=True)
        print("checkpoints directory : ", a.checkpoint_path)

    if os.path.isdir(a.checkpoint_path):
        cp_g = scan_checkpoint(a.checkpoint_path, 'g_')
        cp_do = scan_checkpoint(a.checkpoint_path, 'do_')

    steps = 0
    if cp_g is None or cp_do is None:
        state_dict_do = None
        last_epoch = -1
    else:
        state_dict_g = load_checkpoint(cp_g, device)
        state_dict_do = load_checkpoint(cp_do, device)
        generator.load_state_dict(state_dict_g['generator'])
        mpd.load_state_dict(state_dict_do['mpd'])
        msd.load_state_dict(state_dict_do['msd'])
        msfd.load_state_dict(state_dict_do['msfd'])
        steps = state_dict_do['steps'] + 1
        last_epoch = state_dict_do['epoch']

    if cfg.num_gpus > 1:
        generator = DistributedDataParallel(generator, device_ids=[rank]).to(device)
        mpd = DistributedDataParallel(mpd, device_ids=[rank]).to(device)
        msd = DistributedDataParallel(msd, device_ids=[rank]).to(device)
        msfd = DistributedDataParallel(msfd, device_ids=[rank]).to(device)

    optim_g = torch.optim.AdamW(generator.parameters(), cfg.learning_rate, betas=[cfg.adam_b1, cfg.adam_b2])
    optim_d = torch.optim.AdamW(itertools.chain(msd.parameters(), mpd.parameters(), msfd.parameters()),
                                cfg.learning_rate, betas=[cfg.adam_b1, cfg.adam_b2])

    if state_dict_do is not None:
        optim_g.load_state_dict(state_dict_do['optim_g'])
        optim_d.load_state_dict(state_dict_do['optim_d'])
    # steps = 0
    # last_epoch = -1

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=cfg.lr_decay, last_epoch=last_epoch)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=cfg.lr_decay, last_epoch=last_epoch)

    trainset = HifiGANDataset(cfg, cfg.dataset['training_files'])
    train_sampler = DistributedSampler(trainset) if cfg.num_gpus > 1 else None
    train_loader = DataLoader(trainset,
                              **cfg.dataloader,
                              sampler=train_sampler,
                              collate_fn=HifiGANCollator())


    if rank == 0:
        validset = HifiGANDataset(cfg, cfg.dataset['validation_files'])
        validation_loader = DataLoader(validset, 
                                       batch_size=1,
                                       shuffle=False,
                                       num_workers=1,
                                       drop_last=True,
                                       pin_memory=True,
                                       collate_fn=HifiGANCollator())

        sw = SummaryWriter(os.path.join(a.checkpoint_path, 'logs'))

    mel_extractor = TorchMelSpectrogram(
                sampling_rate=cfg.sampling_rate,
                mel_norm_file=None,
                )

    generator.train()
    mpd.train()
    msd.train()
    msfd.train()
    for epoch in range(max(0, last_epoch), a.training_epochs):
        if rank == 0:
            start = time.time()
            print("Epoch: {}".format(epoch+1))

        if cfg.num_gpus > 1:
            train_sampler.set_epoch(epoch)

        print('iters of an epoch: ', len(train_loader))
        for i, batch in enumerate(train_loader):
            if rank == 0:
                start_b = time.time()
            x = batch["padded_latents"]
            y = batch['padded_wav']
            y_mel = mel_extractor(y) 

            wav_ref = batch["padded_wav24k"]
            mel_ref = mel_extractor(wav_ref)
            wav24k_lens = batch['wav24k_lens']

            x = torch.autograd.Variable(x.to(device, non_blocking=True))
            y = torch.autograd.Variable(y.to(device, non_blocking=True))
            y_mel = torch.autograd.Variable(y_mel.to(device, non_blocking=True))
            mel_ref = torch.autograd.Variable(mel_ref.to(device, non_blocking=True))
            wav24k_lens = torch.autograd.Variable(wav24k_lens.to(device, non_blocking=True))
            mel_ref_lens = wav24k_lens // 256

            feats_lengths = torch.LongTensor([y_mel.size(-1) ] * y_mel.size(0) )
            feats_lengths = torch.autograd.Variable(feats_lengths.to(device, non_blocking=True))

            y = y.unsqueeze(1)

            y_g_hat, contrastive_loss = generator(x, mel_ref.transpose(1,2), mel_ref_lens)
            y_g_hat_mel = mel_extractor(y_g_hat)

            optim_d.zero_grad()

            # MPD
            y_df_hat_r, y_df_hat_g, _, _ = mpd(y, y_g_hat.detach())
            loss_disc_f, losses_disc_f_r, losses_disc_f_g = discriminator_loss(y_df_hat_r, y_df_hat_g)

            # MSD
            y_ds_hat_r, y_ds_hat_g, _, _ = msd(y, y_g_hat.detach())
            loss_disc_s, losses_disc_s_r, losses_disc_s_g = discriminator_loss(y_ds_hat_r, y_ds_hat_g)

            # MSFD
            res_fake = msfd(y_g_hat_mel.detach().transpose(1,2), feats_lengths)
            res_real = msfd(y_mel.transpose(1,2), feats_lengths)
            real_loss = torch.stack([torch.mean((1-w)**2) for w in res_real]).sum()
            fake_loss = torch.stack([torch.mean(w**2) for w in res_fake]).sum()
            loss_disc_msf = real_loss + fake_loss

            loss_disc_all = loss_disc_s + loss_disc_f + loss_disc_msf

            loss_disc_all.backward()
            optim_d.step()

            # Generator
            optim_g.zero_grad()

            # L1 Mel-Spectrogram Loss
            loss_mel = F.l1_loss(y_mel, y_g_hat_mel) * 45

            y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = mpd(y, y_g_hat)
            y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = msd(y, y_g_hat)
            loss_fm_f = feature_loss(fmap_f_r, fmap_f_g)
            loss_fm_s = feature_loss(fmap_s_r, fmap_s_g)
            loss_gen_f, losses_gen_f = generator_loss(y_df_hat_g)
            loss_gen_s, losses_gen_s = generator_loss(y_ds_hat_g)

            d_res = msfd(y_g_hat_mel.transpose(1,2), feats_lengths)
            loss_adv_msfd = torch.stack([torch.mean((1-w)**2) for w in d_res]).sum()
            loss_gen_all = loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f + loss_mel + 0.2 * contrastive_loss + loss_adv_msfd

            loss_gen_all.backward()
            optim_g.step()

            if rank == 0:
                # STDOUT logging
                if steps % a.stdout_interval == 0:
                    with torch.no_grad():
                        mel_error = F.l1_loss(y_mel, y_g_hat_mel).item()

                    print('Steps : {:d}, Gen Loss Total : {:4.3f}, Mel-Spec. Error : {:4.3f}, Contra Loss: {:5.4f}, lr : {:7.6f} , s/b : {:4.3f}'.
                          format(steps, loss_gen_all, mel_error, contrastive_loss, optim_g.param_groups[0]['lr'], time.time() - start_b))

                # checkpointing
                if steps % a.checkpoint_interval == 0 and steps != 0:
                    checkpoint_path = "{}/g_{:08d}".format(a.checkpoint_path, steps)
                    save_checkpoint(checkpoint_path,
                                    {'generator': (generator.module if cfg.num_gpus > 1 else generator).state_dict()})
                    checkpoint_path = "{}/do_{:08d}".format(a.checkpoint_path, steps)
                    save_checkpoint(checkpoint_path, 
                                    {'mpd': (mpd.module if cfg.num_gpus > 1
                                                         else mpd).state_dict(),
                                     'msd': (msd.module if cfg.num_gpus > 1
                                                         else msd).state_dict(),
                                     'msfd': (msfd.module if cfg.num_gpus > 1
                                                         else msfd).state_dict(),
                                     'optim_g': optim_g.state_dict(), 'optim_d': optim_d.state_dict(), 'steps': steps,
                                     'epoch': epoch})
                '''

                # Tensorboard summary logging
                if steps % a.summary_interval == 0:
                    sw.add_scalar("training/gen_loss_total", loss_gen_all, steps)
                    sw.add_scalar("training/mel_spec_error", mel_error, steps)

                # Validation
                if steps % a.validation_interval == 0:  # and steps != 0:
                    generator.eval()
                    torch.cuda.empty_cache()
                    val_err_tot = 0
                    with torch.no_grad():
                        for j, batch in enumerate(validation_loader):
                            # x, y, _, y_mel = batch
                            x = batch["padded_latents"]
                            y = batch['padded_wav']
                            y_mel = mel_extractor(y)
                            wav_ref = batch["padded_wav24k"]
                            mel_ref = mel_extractor(wav_ref)

                            y_g_hat = generator(x.to(device), mel_ref.transpose(1,2).to(device))
                            y_mel = torch.autograd.Variable(y_mel.to(device, non_blocking=True))
                            y_g_hat_mel = mel_extractor(y_g_hat)
                            val_err_tot += F.l1_loss(y_mel, y_g_hat_mel).item()

                            if j <= 4:
                                if steps == 0:
                                    sw.add_audio('gt/y_{}'.format(j), y[0], steps, cfg.sampling_rate)
                                    sw.add_figure('gt/y_spec_{}'.format(j), plot_spectrogram(x[0]), steps)

                                sw.add_audio('generated/y_hat_{}'.format(j), y_g_hat[0], steps, cfg.sampling_rate)
                                y_hat_spec = mel_extractor(y_g_hat)
                                sw.add_figure('generated/y_hat_spec_{}'.format(j),
                                              plot_spectrogram(y_hat_spec.squeeze(0).cpu().numpy()), steps)

                        val_err = val_err_tot / (j+1)
                        sw.add_scalar("validation/mel_spec_error", val_err, steps)

                    generator.train()
                '''

            steps += 1

        scheduler_g.step()
        scheduler_d.step()
        
        if rank == 0:
            print('Time taken for epoch {} is {} sec\n'.format(epoch + 1, int(time.time() - start)))


def main():
    print('Initializing Training Process..')

    parser = argparse.ArgumentParser()

    parser.add_argument('--group_name', default=None)
    parser.add_argument('--checkpoint_path', default='cp_hifigan')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--training_epochs', default=3100, type=int)
    parser.add_argument('--stdout_interval', default=5, type=int)
    parser.add_argument('--checkpoint_interval', default=5000, type=int)
    parser.add_argument('--summary_interval', default=100, type=int)
    parser.add_argument('--validation_interval', default=1000, type=int)
    parser.add_argument('--fine_tuning', default=True, type=bool)

    a = parser.parse_args()

    cfg = OmegaConf.load(a.config)
    build_env(a.config, 'config.yaml', a.checkpoint_path)

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)
        cfg.num_gpus = torch.cuda.device_count()
        print('Batch size per GPU :', cfg.dataloader['batch_size'])
    else:
        pass

    if cfg.num_gpus > 1:
        mp.spawn(train, nprocs=cfg.num_gpus, args=(a, cfg))
    else:
        train(0, a, cfg)


if __name__ == '__main__':
    main()
