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
from torch.optim.lr_scheduler import ReduceLROnPlateau
from ddp_utils import (
    setup_ddp, cleanup_ddp, sync_training_metrics, early_stopping_check
)


def load_checkpoint(checkpoint_path, model, rank=0):
    """
    Load a checkpoint (weights only).

    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into
        rank: DDP rank (for printing)

    Returns:
        bool: True if loaded successfully, False otherwise
    """
    if not os.path.exists(checkpoint_path):
        if rank == 0:
            print(f"⚠ Checkpoint not found: {checkpoint_path}")
            print("Starting training from scratch...\n")
        return False

    if rank == 0:
        print(f"\n{'='*60}")
        print(f"Loading checkpoint: {checkpoint_path}")
        print(f"{'='*60}")

    checkpoint = torch.load(checkpoint_path, map_location=f'cuda:{rank}')

    # Handle state dict (remove 'module.' prefix if present)
    if isinstance(checkpoint, dict):
        state_dict = {k.replace('module.', ''): v for k,
                      v in checkpoint.items()}
    else:
        state_dict = checkpoint

    # Load into model
    if hasattr(model, 'module'):
        model.module.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)

    if rank == 0:
        print(f"✓ Model weights loaded")
        print(f"{'='*60}\n")

    return True


def save_checkpoint(
    filepath,
    model,
    save_weights_only=True
):
    """
    Save model checkpoint (weights only by default for downstream tasks).

    Args:
        filepath: Path to save checkpoint
        model: Model to save
        save_weights_only: If True, save only weights; if False, save full state
    """
    # Get model without DDP wrapper
    model_to_save = model.module if hasattr(model, 'module') else model

    if save_weights_only:
        # Save only model weights
        torch.save(model_to_save.state_dict(), filepath)
    else:
        # This branch kept for compatibility, but not used by default
        checkpoint = model_to_save.state_dict()
        torch.save(checkpoint, filepath)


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

    # ==================== CONFIG ====================
    DATA_DIR = '../dataset/animal-10/'
    BATCH_SIZE_PER_GPU = 128
    NUM_CLASSES = 10
    LR = 1e-3
    EPOCHS = 50
    PATIENCE = 10
    DATA_PERC = 1.0
    IMG_SIZE = 96

    # Pretrained model settings
    PRETRAINED_PATH = "./Models/best_contrastive_IMAGENET-96-FULL.pth"
    MODEL_TYPE = 'contrastive'  # 'contrastive' or 'rotational'
    FREEZE_BACKBONE = False  # Whether to freeze backbone during fine-tuning

    # Output settings
    OUT_FILE = f"finetuned_{MODEL_TYPE}_animal10"

    # Resume fine-tuning settings (optional - loads a previous fine-tuned model)
    RESUME_FROM_FINETUNED = False  # Set to True to continue from a previous fine-tuning
    # Previous fine-tuned checkpoint
    FINETUNED_CHECKPOINT = f"./Models/{OUT_FILE}.pth"
    # ================================================

    # Dataset preparation
    train_dataset, val_dataset = load_dataset(IMG_SIZE, DATA_DIR, 'custom')

    # Optional subsetting
    if DATA_PERC < 1.0:
        gen = torch.Generator().manual_seed(7)
        _, down_stream = torch.utils.data.random_split(
            range(len(train_dataset)), [1 - DATA_PERC, DATA_PERC], generator=gen
        )
        train_dataset = Subset(train_dataset, down_stream.indices)

    if rank == 0:
        print(
            f"Training on {len(train_dataset)} samples ({DATA_PERC*100:.0f}% of dataset)")
        print(f"Validation: {len(val_dataset)} samples\n")

    # Data loaders
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE_PER_GPU, sampler=train_sampler,
        num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE_PER_GPU, sampler=val_sampler,
        num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )

    # Model setup
    if RESUME_FROM_FINETUNED:
        # Continue from a previous fine-tuned checkpoint
        if rank == 0:
            print("=== RESUMING FROM FINE-TUNED MODEL ===")

        # Create model with classifier head
        model = get_linear_model(
            PRETRAINED_PATH,
            NUM_CLASSES,
            type=MODEL_TYPE,
            freeze=FREEZE_BACKBONE
        ).to(rank)
        if rank == 0:
            summary(model, (1, 3, 96, 96))

        # Load fine-tuned weights
        load_checkpoint(FINETUNED_CHECKPOINT, model, rank)
    else:
        # Start fresh fine-tuning from pretrained backbone
        if rank == 0:
            print("=== STARTING FINE-TUNING FROM PRETRAINED BACKBONE ===")

        model = get_linear_model(
            PRETRAINED_PATH,
            NUM_CLASSES,
            type=MODEL_TYPE,
            freeze=FREEZE_BACKBONE
        ).to(rank)

    if rank == 0:
        summary(model, (1, 3, IMG_SIZE, IMG_SIZE))

    model = DDP(model, device_ids=[rank])

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)

    # Initialize training state
    start_epoch = 0
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    # Training loop
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        train_sampler.set_epoch(epoch)

        local_train_loss = 0.0
        local_correct = 0
        local_total = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]",
                    leave=False, disable=(rank != 0))

        for imgs, labels in loop:
            imgs, labels = imgs.to(rank, non_blocking=True), labels.to(
                rank, non_blocking=True)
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

            if rank == 0:
                loop.set_postfix(loss=loss.item())

        # Sync training metrics
        global_loss, global_acc = sync_training_metrics(
            local_train_loss, local_correct, local_total, rank
        )

        # Validation
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, rank, NUM_CLASSES)

        # Model saving and early stopping (on rank 0)
        if rank == 0:
            print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
            print(
                f"  Train Loss: {global_loss:.6f} | Train Acc: {global_acc:.4f}")
            print(f"  Val Loss:   {val_loss:.6f} | Val Acc:   {val_acc:.4f}")

            # Track metrics
            train_losses.append(global_loss)
            train_accs.append(global_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

            # Check for improvement (based on validation loss)
            if val_loss < best_val_loss:
                improvement = best_val_loss - val_loss
                best_val_loss = val_loss
                best_val_acc = val_acc
                patience_counter = 0

                # Save best model (weights only)
                model_to_save = model.module if hasattr(
                    model, 'module') else model
                torch.save(model_to_save.state_dict(),
                           f"./Models/{OUT_FILE}.pth")
                print(
                    f"  ✓ Validation improved by {improvement:.6f} - Model saved.")
            else:
                patience_counter += 1
                print(
                    f"  → No improvement. Patience: {patience_counter}/{PATIENCE}")

                if patience_counter >= PATIENCE:
                    print("\n⚠ Early stopping triggered!")
                    break

        # Broadcast early stopping decision to all ranks
        should_stop = torch.tensor(
            [patience_counter >= PATIENCE], dtype=torch.bool, device=rank)
        torch.distributed.broadcast(should_stop, src=0)

        if should_stop.item():
            break

        scheduler.step(val_loss)

    # Final reporting (rank 0 only)
    if rank == 0:
        print(f"\n{'='*60}")
        print("TRAINING COMPLETED")
        print(f"{'='*60}")
        print(f"Best Validation Loss: {best_val_loss:.6f}")
        print(f"Best Validation Accuracy: {best_val_acc:.4f}")
        print(f"{'='*60}\n")

        # Plot metrics
        epochs_range = range(1, len(train_losses) + 1)
        plot_metrics(epochs_range, train_losses, val_losses, train_accs, val_accs,
                     save_path=f"{OUT_FILE}_metrics.png")
        print(f"✓ Metrics plot saved: {OUT_FILE}_metrics.png")

        # Log to CSV
        final_acc = best_val_acc
        log_results_to_csv(
            filename="experiment_results.csv",
            data_perc=DATA_PERC,
            checkpoint_path=PRETRAINED_PATH,
            final_acc=final_acc
        )
        print(f"✓ Results logged to experiment_results.csv\n")

    cleanup_ddp()


if __name__ == "__main__":
    main()
