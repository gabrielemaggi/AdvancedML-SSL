# main_ddp.py
import os

import torch
import torch.distributed as dist
import torch.optim as optim
from dataset import *
from model import *
from pytorch_metric_learning import losses
from pytorch_metric_learning.utils import distributed as pml_dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchinfo import summary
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
    BATCH_SIZE_PER_GPU = 128
    EPOCHS = 100
    PATIENCE = 10  # 500
    LR = 1e-3
    data_perc = 1.0
    IMG_SIZE = 64

    # Transforms & Data
    transform = get_transforms(IMG_SIZE, IMG_SIZE)  # Augumentation Train
    # val_transform = get_val_transforms(IMG_SIZE, IMG_SIZE) # Augmentation Validation (only normalization)

    # full_data = datasets.CIFAR10(root="../dataset/", train=True, download=True)
    full_data = datasets.ImageFolder(DATA_DIR)

    # Subset the dataset
    if data_perc < 1.0:
        gen = torch.Generator().manual_seed(7)  # Random seed
        _, subset = torch.utils.data.random_split(
            range(len(full_data)), [1 - data_perc, data_perc], generator=gen)
        full_data = Subset(full_data, subset.indices)
    else:
        full_data = full_data

    # print(len(full_data))
    # Split dataset
    gen = torch.Generator().manual_seed(42)  # Random seed
    train_idx, val_idx = torch.utils.data.random_split(
        range(len(full_data)), [0.95, 0.05], generator=gen)
    # only for learning rate and patience

    # Wrapper for constrative task
    train_ds = ContrastiveDataset(
        Subset(full_data, train_idx.indices), transform)
    val_ds = ContrastiveDataset(Subset(full_data, val_idx.indices), transform)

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
    if rank == 0:
        summary(model, (1, 3, 64, 64))
    model = DDP(model, device_ids=[rank])

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)

    criterion = losses.NTXentLoss(temperature=0.5).to(rank)
    # criterion = pml_dist.DistributedLossWrapper(criterion)
    # NTXentLoss(temperature=0.5).to(rank)

    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')
    patience_counter = 0

    model.train()
    for epoch in range(EPOCHS):
        loop = tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)

        local_train_loss = 0.0
        local_correct = 0
        local_total = 0

        train_sampler.set_epoch(epoch)
        for img1, img2 in loop:
            img1, img2 = img1.to(rank, non_blocking=True), img2.to(
                rank, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            # Shape: [2*B, 3, 224, 224]
            images = torch.cat([img1, img2], dim=0)
            z = model(images)  # Shape: [2*B, out_dim]
            # Split them back for the loss function
            # z1, _ = torch.split(z, img1.size(0), dim=0)

            indices = torch.arange(img1.size(0), device=img1.device)
            labels = torch.cat([indices, indices], dim=0)
            loss = criterion(z, labels)

            loss.backward()
            optimizer.step()
            # scaler.update()

            # Calculate the loss across all 4 GPUS.
            local_train_loss += loss.item() * img1.size(0)
            local_total += labels.size(0)

        metrics = torch.tensor([local_train_loss, local_total], device=rank)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

        global_loss = metrics[0].item() / metrics[1].item()
        global_acc = metrics[1].item() / metrics[1].item()

        # --- VALIDATION ---
        metrics_val = torch.tensor([0.0, 0.0]).to(rank)  # [loss, total]

        model.eval()
        with torch.no_grad():
            for img1, img2 in val_loader:
                img1, img2 = img1.to(rank, non_blocking=True), img2.to(
                    rank, non_blocking=True)

                # Shape: [2*B, 3, 224, 224]
                images = torch.cat([img1, img2], dim=0)
                z = model(images)  # Shape: [2*B, out_dim]
                # z1, z2 = torch.split(z, img1.size(0), dim=0)

                indices = torch.arange(img1.size(0), device=img1.device)
                labels = torch.cat([indices, indices], dim=0)
                loss = criterion(z, labels)

                metrics_val[0] += loss.item() * img1.size(0)
                metrics_val[1] += img1.size(0)

        torch.distributed.all_reduce(
            metrics_val, op=torch.distributed.ReduceOp.SUM)
        avg_loss = metrics[0].item() / metrics[1].item()

        if rank == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] "
                  f"Train Loss: {global_loss:.6f} | "
                  f"Val Loss: {avg_loss:.6f}")

            # --- Early Stopping & Checkpointing ---
            if avg_loss < best_val_loss:
                best_val_loss = avg_loss
                patience_counter = 0
                torch.save(model.module.state_dict(),
                           "best_contrastive_model_IMAGENET-64-FULL.pth")
                print("  -> Validation loss improved. Model saved.")
            else:
                patience_counter += 1
                print(
                    f"  -> No improvement. Patience {patience_counter}/{PATIENCE}")

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

            # Validation logic (Rank 0 only for logging)
            # print(f"Epoch {epoch} finished. Avg Loss: {train_loss/len(train_loader):.4f}")
            # torch.save(model.module.state_dict(), "best_ddp_model.pth")

        # LR scheduler
        scheduler.step(avg_loss)
    cleanup()


if __name__ == "__main__":
    main()
