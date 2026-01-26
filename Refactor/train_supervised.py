import csv
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from model import *
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm
from torchinfo import summary
from dataset import *
from ddp_utils import (
    setup_ddp, cleanup_ddp, sync_training_metrics, early_stopping_check
)


def evaluate(model, loader, criterion, rank, num_classes):
    """Validation loop for classification tasks."""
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


def plot_metrics(epochs_range, train_losses, val_losses, train_accs, val_accs,
                 save_path="linear_probe_metrics.png"):
    """Create and save training/validation plots (rank 0 only)."""
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_losses, label='Train Loss')
    plt.plot(epochs_range, val_losses, label='Val Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_accs, label='Train Acc')
    plt.plot(epochs_range, val_accs, label='Val Acc')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def log_results_to_csv(filename, data_perc, checkpoint_path, final_acc):
    """Append experiment results to CSV file (rank 0 only)."""
    file_exists = os.path.isfile(filename)
    headers = ['data_perc', 'checkpoint_path', 'final_accuracy']

    with open(filename, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            'data_perc': data_perc,
            'checkpoint_path': checkpoint_path,
            'final_accuracy': f"{final_acc:.4f}"
        })


def main():
    rank = setup_ddp()

    # Config
    DATA_DIR = '../dataset/animal-10/'
    BATCH_SIZE = 256
    NUM_CLASSES = 10
    LR = 1e-3
    EPOCHS = 20
    data_perc = 0.25
    IMG_SIZE = 64
    PATIENCE = 5
    CHECKPOINT_PATH = "best_rotational_ANIM10-64-FULL.pth"
    SAVE_PATH = f"./Models/SUP_{CHECKPOINT_PATH}"

    # Dataset preparation (using your existing loader)
    train_dataset, val_dataset = load_dataset(IMG_SIZE, DATA_DIR, 'custom')

    # Optional subsetting
    if data_perc < 1.0:
        gen = torch.Generator().manual_seed(7)
        _, down_stream = torch.utils.data.random_split(
            range(len(train_dataset)), [1 - data_perc, data_perc], generator=gen
        )
        train_dataset = Subset(train_dataset, down_stream.indices)

    if rank == 0:
        print(
            f"Training on {len(train_dataset)} samples ({data_perc*100:.0f}% of dataset)")

    # Data loaders with DistributedSampler
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler,
        num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, sampler=val_sampler,
        num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )

    # Model setup (using your existing get_linear_model)
    model = get_linear_model(
        f"./Models/{CHECKPOINT_PATH}",
        NUM_CLASSES,
        type='rotational',  # Preserved exact signature for compatibility
        freeze=False
    ).to(rank)

    if rank == 0:
        summary(model, (1, 3, 64, 64))

    model = DDP(model, device_ids=[rank])

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )

    # Tracking metrics
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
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

        # Sync training metrics using ddp_utils
        global_loss, global_acc = sync_training_metrics(
            local_train_loss, local_correct, local_total, rank
        )

        # Validation
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, rank, NUM_CLASSES)

        # Early stopping using ddp_utils (rank 0 decides + broadcast)
        should_stop, best_val_loss, patience_counter = early_stopping_check(
            rank, val_loss, best_val_loss, patience_counter, PATIENCE,
            model, SAVE_PATH
        )

        # Rank 0: logging and metric tracking
        if rank == 0:
            print(f"Epoch {epoch+1}: Train Loss: {global_loss:.4f} | Acc: {global_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

            train_losses.append(global_loss)
            train_accs.append(global_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

        if should_stop:
            if rank == 0:
                print("Early stopping triggered.")
            break

    # Final reporting (rank 0 only)
    if rank == 0:
        epochs_range = range(1, len(train_losses) + 1)

        # Plot metrics
        plot_metrics(epochs_range, train_losses,
                     val_losses, train_accs, val_accs)

        # Log to CSV
        final_acc = val_accs[-1] if val_accs else 0.0
        log_results_to_csv(
            filename="experiment_results.csv",
            data_perc=data_perc,
            checkpoint_path=CHECKPOINT_PATH,
            final_acc=final_acc
        )
        print(f"Results logged to experiment_results.csv")

    cleanup_ddp()


if __name__ == "__main__":
    main()
