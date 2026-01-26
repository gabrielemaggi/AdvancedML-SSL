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


def evaluate(model, loader, criterion, rank, num_classes):
    model.eval()
    metrics = torch.tensor([0.0, 0.0, 0.0]).to(rank)  # [loss, correct, total]

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(rank), labels.to(rank)
            labels_on_hot = F.one_hot(labels, num_classes=num_classes).float()

            outputs = model(imgs)
            loss = criterion(outputs, labels_on_hot)
            _, preds = torch.max(outputs, 1)

            metrics[0] += loss.item() * imgs.size(0)
            metrics[1] += (preds == labels).sum().item()
            metrics[2] += labels.size(0)

    torch.distributed.all_reduce(metrics, op=torch.distributed.ReduceOp.SUM)

    avg_loss = metrics[0].item() / metrics[2].item()
    acc = metrics[1].item() / metrics[2].item()
    return avg_loss, acc


def main():
    rank = setup()

    # Config
    DATA_DIR = '../dataset/imagenet-1k-0'
    BATCH_SIZE_PER_GPU = 128
    EPOCHS = 100
    PATIENCE = 10  # 500
    LR = 1e-3
    IMG_SIZE = 64
    NUM_CLASSES = 4

    # Transforms & Data
    transform = get_transforms(IMG_SIZE, IMG_SIZE)  # Augumentation Train
    # val_transform = get_val_transforms(IMG_SIZE, IMG_SIZE) # Augmentation Validation (only normalization)

    # full_data = datasets.CIFAR10(root="../dataset/", train=True, download=True)
    full_data = datasets.ImageFolder(DATA_DIR)

    data_perc = 1.0
    # Subset the dataset
    if data_perc < 1.0:
        gen = torch.Generator().manual_seed(7)  # Random seed
        _, subset = torch.utils.data.random_split(
            range(len(full_data)), [1 - data_perc, data_perc], generator=gen)  # split 80-20
        full_data = Subset(full_data, subset.indices)
    else:
        full_data = full_data

    # Split dataset
    gen = torch.Generator().manual_seed(42)  # Random seed
    train_idx, val_idx = torch.utils.data.random_split(
        range(len(full_data)), [0.8, 0.2], generator=gen)  # split 80-20

    # Wrapper for constrative task
    train_ds = RotationDataset(Subset(full_data, train_idx.indices), transform)
    val_ds = RotationDataset(Subset(full_data, val_idx.indices), transform)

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
    model = RotationalCNN().to(rank)
    if rank == 0:
        summary(model, (1, 3, 64, 64))
    model = DDP(model, device_ids=[rank])

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)

    criterion = nn.CrossEntropyLoss()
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
        for imgs, labels in loop:
            imgs, labels = imgs.to(rank), labels.to(rank)

            labels_on_hot = F.one_hot(labels, num_classes=NUM_CLASSES).float()

            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs)
            loss = criterion(outputs, labels_on_hot)
            loss.backward()
            optimizer.step()

            local_train_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            local_correct += (preds == labels).sum().item()
            local_total += labels.size(0)

        # --- Synchronize Training Metrics ---
        metrics = torch.tensor(
            [local_train_loss, local_correct, local_total], device=rank)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

        global_loss = metrics[0].item() / metrics[2].item()
        global_acc = metrics[1].item() / metrics[2].item()

        # --- Validation Loop ---
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, rank, NUM_CLASSES)

        # --- Early Stopping Logic (Rank 0 controls, then broadcasts) ---
        stop_signal = torch.tensor(0, device=rank)  # 0 = continue, 1 = stop

        if rank == 0:
            print(
                f"Epoch {epoch+1}: Train Loss: {global_loss:.4f} | Acc: {global_acc:.2f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.module.state_dict(),
                           "best_rotational_IMAGENET-64-FULL.pth")
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    stop_signal += 1

        # Broadcast the stop signal to all ranks
        dist.broadcast(stop_signal, src=0)
        if stop_signal.item() > 0:
            break

        # LR scheduler
        scheduler.step(val_loss)
    cleanup()


if __name__ == "__main__":
    main()
