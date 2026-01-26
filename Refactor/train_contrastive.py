import os
import torch
import torch.optim as optim
from torchvision import datasets
from tqdm import tqdm
from dataset import *
from model import *
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pytorch_metric_learning import losses
from ddp_utils import (
    setup_ddp, cleanup_ddp, prepare_dataset_splits, create_ddp_loaders,
    init_model_ddp, sync_scalar_metrics, early_stopping_check
)


def main():
    rank = setup_ddp()

    # Config
    DATA_DIR = '../dataset/animal-10'
    BATCH_SIZE_PER_GPU = 128
    EPOCHS = 100
    PATIENCE = 10
    LR = 1e-3
    DATA_PERC = 1.0
    IMG_SIZE = 64
    TRAIN_RATIO = 0.95  # Different split ratio for contrastive task
    OUT_FILE = "best_c_model_IMAGENET-64-FULL"
    # Data preparation
    transform = get_transforms(IMG_SIZE, IMG_SIZE)
    full_data = datasets.ImageFolder(DATA_DIR)

    train_idx, val_idx, full_data = prepare_dataset_splits(
        full_data, data_perc=DATA_PERC, train_ratio=TRAIN_RATIO,
        subset_seed=7, split_seed=42
    )

    train_loader, val_loader, train_sampler = create_ddp_loaders(
        ContrastiveDataset, full_data, transform,
        train_idx, val_idx, BATCH_SIZE_PER_GPU
    )

    # Model setup
    model = init_model_ddp(ContrastiveCNN, rank, input_shape=(1, 3, 64, 64))

    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)
    criterion = losses.NTXentLoss(temperature=0.5).to(rank)
    best_val_loss = float('inf')
    patience_counter = 0

    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        loop = tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)
        train_sampler.set_epoch(epoch)

        local_train_loss = 0.0
        local_total = 0

        for img1, img2 in loop:
            img1, img2 = img1.to(rank, non_blocking=True), img2.to(
                rank, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            images = torch.cat([img1, img2], dim=0)
            z = model(images)

            indices = torch.arange(img1.size(0), device=img1.device)
            labels = torch.cat([indices, indices], dim=0)
            loss = criterion(z, labels)

            loss.backward()
            optimizer.step()

            local_train_loss += loss.item() * img1.size(0)
            local_total += labels.size(0)

        # Sync training metrics (no accuracy for contrastive)
        global_loss = sync_scalar_metrics(local_train_loss, local_total, rank)

        # Validation loop
        model.eval()
        metrics_val = torch.tensor([0.0, 0.0]).to(rank)  # [loss, total]

        with torch.no_grad():
            for img1, img2 in val_loader:
                img1, img2 = img1.to(rank, non_blocking=True), img2.to(
                    rank, non_blocking=True)
                images = torch.cat([img1, img2], dim=0)
                z = model(images)

                indices = torch.arange(img1.size(0), device=img1.device)
                labels = torch.cat([indices, indices], dim=0)
                loss = criterion(z, labels)

                metrics_val[0] += loss.item() * img1.size(0)
                metrics_val[1] += img1.size(0)

        torch.distributed.all_reduce(
            metrics_val, op=torch.distributed.ReduceOp.SUM)
        # Fixed: uses metrics_val
        avg_loss = metrics_val[0].item() / metrics_val[1].item()

        # Early stopping check (rank 0 decides)
        should_stop, best_val_loss, patience_counter = early_stopping_check(
            rank, avg_loss, best_val_loss, patience_counter, PATIENCE,
            model, OUT_FILE
        )

        if rank == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] "
                  f"Train Loss: {global_loss:.6f} | "
                  f"Val Loss: {avg_loss:.6f}")

            if avg_loss < best_val_loss:
                print("  -> Validation loss improved. Model saved.")
            else:
                print(
                    f"  -> No improvement. Patience {patience_counter}/{PATIENCE}")

            if should_stop:
                print("Early stopping triggered.")

        if should_stop:
            break

        scheduler.step(avg_loss)

    cleanup_ddp()


if __name__ == "__main__":
    main()
