import os
import torch
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets
from tqdm import tqdm
from dataset import *
from model import *
from torch.optim.lr_scheduler import ReduceLROnPlateau
from ddp_utils import (
    setup_ddp, cleanup_ddp, prepare_dataset_splits, create_ddp_loaders,
    init_model_ddp, sync_training_metrics, early_stopping_check
)


def evaluate(model, loader, criterion, rank, num_classes):
    """Validation loop for rotation classification task."""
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
    rank = setup_ddp()

    # Config
    DATA_DIR = '../dataset/imagenet-1k-0'
    BATCH_SIZE_PER_GPU = 128
    EPOCHS = 100
    PATIENCE = 10
    LR = 1e-3
    IMG_SIZE = 96
    NUM_CLASSES = 4
    DATA_PERC = 1.0
    OUT_FILE = "best_rotational_IMAGENET-96-FULL.pth"

    # Data preparation
    transform = get_transforms(IMG_SIZE, IMG_SIZE, rotation=False)
    full_data = datasets.ImageFolder(DATA_DIR)

    train_idx, val_idx, full_data = prepare_dataset_splits(
        full_data, data_perc=DATA_PERC, train_ratio=0.8,
        subset_seed=7, split_seed=42
    )

    train_loader, val_loader, train_sampler = create_ddp_loaders(
        RotationDataset, full_data, transform,
        train_idx, val_idx, BATCH_SIZE_PER_GPU
    )

    # Model setup
    model = init_model_ddp(RotationalCNN, rank, input_shape=(1, 3, 64, 64))

    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)
    criterion = torch.nn.CrossEntropyLoss()
    best_val_loss = float('inf')
    patience_counter = 0

    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        loop = tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)
        train_sampler.set_epoch(epoch)

        local_train_loss = 0.0
        local_correct = 0
        local_total = 0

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

        # Sync training metrics
        global_loss, global_acc = sync_training_metrics(
            local_train_loss, local_correct, local_total, rank
        )

        # Validation
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, rank, NUM_CLASSES)

        # Early stopping check (rank 0 decides + broadcast)
        should_stop, best_val_loss, patience_counter = early_stopping_check(
            rank, val_loss, best_val_loss, patience_counter, PATIENCE,
            model, OUT_FILE
        )

        if rank == 0:
            print(f"Epoch {epoch+1}: Train Loss: {global_loss:.4f} | Acc: {global_acc:.2f} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if should_stop:
            break

        scheduler.step(val_loss)

    cleanup_ddp()


if __name__ == "__main__":
    main()
