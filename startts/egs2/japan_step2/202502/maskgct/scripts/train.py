from models.tts.maskgct.maskgct_utils import *
from huggingface_hub import hf_hub_download
import safetensors
import soundfile as sf
from torch.optim import AdamW
from torch.utils.data import DataLoader
from .dataset import T2SDataset, collate_fn
from torch.optim.lr_scheduler import LinearLR, SequentialLR


if __name__ == "__main__":

    # build model
    device = torch.device("cuda:0")
    # device = 'cpu'
    cfg_path = "./models/tts/maskgct/config/maskgct.json"
    cfg = load_config(cfg_path).model.t2s_model

    model = MaskGCT_T2S(cfg=cfg).to(device)
    CodeBookSize = cfg.cond_codebook_size
    print(CodeBookSize)

    # download t2s model ckpt
    t2s_model_ckpt = hf_hub_download(
        "amphion/MaskGCT", filename="t2s_model/model.safetensors"
    )
    print(t2s_model_ckpt)

    state_dict = safetensors.torch.load_file(t2s_model_ckpt)
    model.load_state_dict(state_dict)
    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=1e-5,
        betas=(0.9, 0.96),
        weight_decay=0.02
    )# Yeah just put the optimizer you pick here
    criterion = torch.nn.CrossEntropyLoss()

    batchSize = 4
    num_epochs = 200 
    warmup_steps = 100
    log_step = 10
    ckptDir = 'exp/t2s'

    dataset = T2SDataset('/speechfs03/users/siyi/data/train.meta')
    dataloader = DataLoader(dataset, batch_size=batchSize, shuffle=True, collate_fn=collate_fn)

    total_steps = len(dataloader) * num_epochs
    decay_steps = total_steps - warmup_steps

    warmup_scheduler = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps)
    decay_scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=1e-8, total_iters=decay_steps)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, decay_scheduler], milestones=[warmup_steps])

    progress_bar = tqdm(dataloader, unit="step")
    step = 0
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch in progress_bar:
            optimizer.zero_grad()

            # Move data to device
            x0 = batch['semantic_code'].to(device)
            x_mask = batch['semantic_mask'].to(device)
            phone_ids = batch['phone_ids'].to(device)
            phone_mask = batch['phone_mask'].to(device)

            # Ohh you need the x_mask and phone_mask for batches and ignoring padded tokens! RIGHT!
        
            # Forward pass
            logits, final_mask, _, prompt_len, mask_prob = model(
                x0, x_mask, phone_ids, phone_mask
            )

            #use reshape to flatten tensors
            logits_flat = logits.reshape(-1, CodeBookSize)
            x0_flat = x0.reshape(-1)
            final_mask = final_mask.reshape(-1)
            logits_flat = logits_flat[final_mask > 0]
            x0_flat = x0_flat[final_mask > 0]
            loss = criterion(logits_flat, x0_flat)

            loss.backward()
            optimizer.step()
            scheduler.step()

            step += 1
        
            total_loss += loss.detach().item()
            progress_bar.set_postfix(step=str(step), loss=loss.detach().item())
            if step % log_step == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.detach().item()}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss}")

        # Save model and optimizer state dictionaries
        if (epoch + 1) % 10 == 0:  # Save every 10 epochs
            torch.save({
                #'epoch': epoch,
                'model': model.state_dict(),
                'opt': optimizer.state_dict(),
                #'loss': loss,
            }, ckptDir + 'newT2S_epoch{}.pt'.format(epoch))

