# main_ddp.py
import os

import torch
import torch.distributed as dist
import torch.optim as optim
from dataset import *
from model import *
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import datasets
from tqdm import tqdm
from train_utils import *


def setup():
    dist.init_process_group("nccl")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    return rank

def cleanup():
    dist.destroy_process_group()

def main():
    rank = setup()

    # Config
    DATA_DIR = '../dataset/imagenet-1k-0'
    BATCH_SIZE_PER_GPU = 512
    EPOCHS = 10
    PATIENCE = 5
    LR = 1e-3
    IMG_SIZE = 224

    # Transforms & Data
    transform = get_transforms(IMG_SIZE, IMG_SIZE)
    val_transform = get_val_transforms(IMG_SIZE, IMG_SIZE)
    full_data = datasets.ImageFolder(DATA_DIR)

    gen = torch.Generator().manual_seed(42)
    train_idx, val_idx = torch.utils.data.random_split(range(len(full_data)), [0.8, 0.2], generator=gen)

    train_ds = ContrastiveDataset(Subset(full_data, train_idx.indices), transform)
    val_ds = ContrastiveDataset(Subset(full_data, val_idx.indices), val_transform)

    train_sampler = DistributedSampler(train_ds, shuffle=True)
    val_sampler = DistributedSampler(val_ds, shuffle=False)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE_PER_GPU, sampler=train_sampler,
        num_workers=8, pin_memory=True, persistent_workers=True
    )

    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE_PER_GPU, sampler=val_sampler,
        num_workers=8, pin_memory=True, persistent_workers=True
    )

    # Model (pure logic) → then wrap with DDP
    model = ContrastiveAlexNet().to(rank)
    model = DDP(model, device_ids=[rank])

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = NTXentLoss(temperature=0.5).to(rank)
    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(EPOCHS):
        train_sampler.set_epoch(epoch)
        model.train()

        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", disable=(rank != 0))

        for img1, img2 in pbar:
            img1, img2 = img1.to(rank, non_blocking=True), img2.to(rank, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            images = torch.cat([img1, img2], dim=0) # Shape: [2*B, 3, 224, 224]

            z = model(images) # Shape: [2*B, out_dim]

            # Split them back for the loss function
            z1, z2 = torch.split(z, img1.size(0), dim=0)

            loss = criterion(z1, z2)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            if rank == 0: pbar.set_postfix(loss=loss.item())

        # Validation on pretex task:
        avg_train_loss = train_loss / len(train_loader)

        # --- VALIDATION ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for img1, img2 in val_loader:
                img1, img2 = img1.to(rank, non_blocking=True), img2.to(rank, non_blocking=True)

                images = torch.cat([img1, img2], dim=0) # Shape: [2*B, 3, 224, 224]
                z = model(images) # Shape: [2*B, out_dim]
                z1, z2 = torch.split(z, img1.size(0), dim=0)

                loss = criterion(z1, z2)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        if rank == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] "
                    f"Train Loss: {avg_train_loss:.6f} | "
                    f"Val Loss: {avg_val_loss:.6f}")

            # --- Early Stopping & Checkpointing ---
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), "best_contrastive_model.pth")
                print("  -> Validation loss improved. Model saved.")
            else:
                patience_counter += 1
                print(f"  -> No improvement. Patience {patience_counter}/{PATIENCE}")

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

            # Validation logic (Rank 0 only for logging)
            print(f"Epoch {epoch} finished. Avg Loss: {train_loss/len(train_loader):.4f}")
            torch.save(model.module.state_dict(), "best_ddp_model.pth")

    cleanup()





if __name__ == "__main__":
    main()
