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


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, rank=0):
    """
    Load a checkpoint to resume training or fine-tune.

    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to restore state
        scheduler: Optional scheduler to restore state
        rank: DDP rank (for printing)

    Returns:
        dict: Checkpoint info (epoch, best_val_loss, etc.)
    """
    if not os.path.exists(checkpoint_path):
        if rank == 0:
            print(f"⚠ Checkpoint not found: {checkpoint_path}")
            print("Starting training from scratch...\n")
        return None

    if rank == 0:
        print(f"\n{'='*60}")
        print(f"Loading checkpoint: {checkpoint_path}")
        print(f"{'='*60}")

    checkpoint = torch.load(checkpoint_path, map_location=f'cuda:{rank}')

    # Load model weights
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        # Full checkpoint with optimizer, scheduler, etc.
        model_state = checkpoint['model_state_dict']

        # Handle DDP wrapper
        if hasattr(model, 'module'):
            model.module.load_state_dict(model_state)
        else:
            model.load_state_dict(model_state)

        # Load optimizer state
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if rank == 0:
                print("✓ Optimizer state restored")

        # Load scheduler state
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if rank == 0:
                print("✓ Scheduler state restored")

        # Get training info
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        patience_counter = checkpoint.get('patience_counter', 0)

        if rank == 0:
            print(f"✓ Model weights loaded")
            print(f"  Resuming from epoch: {start_epoch}")
            print(f"  Best val loss: {best_val_loss:.6f}")
            print(f"  Patience counter: {patience_counter}")
            print(f"{'='*60}\n")

        return {
            'epoch': start_epoch,
            'best_val_loss': best_val_loss,
            'patience_counter': patience_counter
        }

    else:
        # Simple state dict (weights only)
        # Handle DDP wrapper and module. prefix
        state_dict = checkpoint
        if isinstance(state_dict, dict):
            # Remove 'module.' prefix if present
            state_dict = {k.replace('module.', ''): v for k,
                          v in state_dict.items()}

        if hasattr(model, 'module'):
            model.module.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)

        if rank == 0:
            print(f"✓ Model weights loaded (weights only)")
            print(f"  Starting fresh training with pretrained weights")
            print(f"{'='*60}\n")

        return {
            'epoch': 0,
            'best_val_loss': float('inf'),
            'patience_counter': 0
        }


def save_checkpoint(
    filepath,
    model,
    optimizer,
    scheduler,
    epoch,
    best_val_loss,
    patience_counter,
    save_full=True
):
    """
    Save a checkpoint with full training state or just model weights.

    Args:
        filepath: Path to save checkpoint
        model: Model to save
        optimizer: Optimizer
        scheduler: Scheduler
        epoch: Current epoch
        best_val_loss: Best validation loss so far
        patience_counter: Early stopping patience counter
        save_full: If True, save optimizer/scheduler state; if False, only weights
    """
    # Get model without DDP wrapper
    model_to_save = model.module if hasattr(model, 'module') else model

    if save_full:
        # Save complete training state
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val_loss,
            'patience_counter': patience_counter,
        }
    else:
        # Save only model weights
        checkpoint = model_to_save.state_dict()

    torch.save(checkpoint, filepath)


def main():
    rank = setup_ddp()

    # ==================== CONFIG ====================
    DATA_DIR = '../dataset/imagenet-1k-0'
    BATCH_SIZE_PER_GPU = 312
    EPOCHS = 100
    PATIENCE = 10
    LR = 1e-3
    DATA_PERC = 0.4
    IMG_SIZE = 96
    TRAIN_RATIO = 0.90
    OUT_FILE = "best_contrastive_IMAGENET-96-FULL-2"

    # Resume training settings
    RESUME_TRAINING = True  # Set to True to resume from checkpoint
    RESUME_CHECKPOINT = "./Models/best_contrastive_IMAGENET-96-FULL.pth"
    RESUME_OPTIMIZER = False  # Whether to restore optimizer state
    RESUME_SCHEDULER = False  # Whether to restore scheduler state

    # Checkpoint saving settings
    SAVE_FULL_CHECKPOINT = False  # Save optimizer/scheduler state
    SAVE_INTERVAL = 10  # Save checkpoint every N epochs (0 = disabled)
    # ================================================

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

    # Initialize training state
    start_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0

    # Load checkpoint if resuming
    if RESUME_TRAINING:
        checkpoint_info = load_checkpoint(
            RESUME_CHECKPOINT,
            model,
            optimizer if RESUME_OPTIMIZER else None,
            scheduler if RESUME_SCHEDULER else None,
            rank
        )

        if checkpoint_info is not None:
            start_epoch = checkpoint_info['epoch']
            best_val_loss = checkpoint_info['best_val_loss']
            patience_counter = checkpoint_info['patience_counter']

    # Training loop
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        train_sampler.set_epoch(epoch)

        # Training metrics
        local_train_loss = 0.0
        local_train_batches = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]",
                    leave=False, disable=(rank != 0))

        for img1, img2 in loop:
            img1, img2 = img1.to(rank, non_blocking=True), img2.to(
                rank, non_blocking=True)
            batch_size = img1.size(0)

            optimizer.zero_grad(set_to_none=True)

            # Forward pass
            images = torch.cat([img1, img2], dim=0)
            z = model(images)

            # Contrastive loss
            indices = torch.arange(batch_size, device=rank)
            labels = torch.cat([indices, indices], dim=0)
            loss = criterion(z, labels)

            loss.backward()
            optimizer.step()

            # Accumulate metrics
            local_train_loss += loss.item() * batch_size
            local_train_batches += batch_size

            if rank == 0:
                loop.set_postfix(loss=loss.item())

        # Sync training metrics
        global_train_loss = sync_scalar_metrics(
            local_train_loss, local_train_batches, rank)

        # Validation loop
        model.eval()
        local_val_loss = 0.0
        local_val_batches = 0

        with torch.no_grad():
            for img1, img2 in val_loader:
                img1, img2 = img1.to(rank, non_blocking=True), img2.to(
                    rank, non_blocking=True)
                batch_size = img1.size(0)

                images = torch.cat([img1, img2], dim=0)
                z = model(images)

                indices = torch.arange(batch_size, device=rank)
                labels = torch.cat([indices, indices], dim=0)
                loss = criterion(z, labels)

                local_val_loss += loss.item() * batch_size
                local_val_batches += batch_size

        # Sync validation metrics
        avg_val_loss = sync_scalar_metrics(
            local_val_loss, local_val_batches, rank)

        # Early stopping and model saving (on rank 0)
        if rank == 0:
            print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
            print(f"  Train Loss: {global_train_loss:.6f}")
            print(f"  Val Loss:   {avg_val_loss:.6f}")

            # Check for improvement
            if avg_val_loss < best_val_loss:
                improvement = best_val_loss - avg_val_loss
                best_val_loss = avg_val_loss
                patience_counter = 0

                # Save best model
                save_checkpoint(
                    f"./Models/{OUT_FILE}.pth",
                    model, optimizer, scheduler,
                    epoch, best_val_loss, patience_counter,
                    save_full=SAVE_FULL_CHECKPOINT
                )
                print(
                    f"  ✓ Validation improved by {improvement:.6f} - Model saved.")
            else:
                patience_counter += 1
                print(
                    f"  → No improvement. Patience: {patience_counter}/{PATIENCE}")

                if patience_counter >= PATIENCE:
                    print("\n⚠ Early stopping triggered!")
                    break

            # Periodic checkpoint saving
            if SAVE_INTERVAL > 0 and (epoch + 1) % SAVE_INTERVAL == 0:
                periodic_path = f"./Models/{OUT_FILE}_epoch{epoch+1}.pth"
                save_checkpoint(
                    periodic_path,
                    model, optimizer, scheduler,
                    epoch, best_val_loss, patience_counter,
                    save_full=SAVE_FULL_CHECKPOINT
                )
                print(f"Periodic checkpoint saved: {periodic_path}")

        # Broadcast early stopping decision to all ranks
        should_stop = torch.tensor(
            [patience_counter >= PATIENCE], dtype=torch.bool, device=rank)
        torch.distributed.broadcast(should_stop, src=0)

        if should_stop.item():
            break

        scheduler.step(avg_val_loss)

    cleanup_ddp()


if __name__ == "__main__":
    main()
