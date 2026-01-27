import csv
import json
import time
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
from dataset import *
from torch.optim.lr_scheduler import ReduceLROnPlateau
from ddp_utils import setup_ddp, cleanup_ddp, sync_training_metrics


def load_checkpoint(checkpoint_path, model, rank=0):
    """Load checkpoint (weights only)."""
    if not os.path.exists(checkpoint_path):
        if rank == 0:
            print(f"⚠ Checkpoint not found: {checkpoint_path}")
        return False

    checkpoint = torch.load(checkpoint_path, map_location=f'cuda:{rank}')
    state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items(
    )} if isinstance(checkpoint, dict) else checkpoint

    if hasattr(model, 'module'):
        model.module.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)

    return True


def evaluate(model, loader, criterion, rank, num_classes):
    """Validation loop."""
    model.eval()
    metrics = torch.tensor([0.0, 0.0, 0.0]).to(rank)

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
    return metrics[0].item() / metrics[2].item(), metrics[1].item() / metrics[2].item()


def train_single_model(
    model_config,
    train_loader,
    val_loader,
    train_sampler,
    num_classes,
    epochs,
    patience,
    lr,
    rank
):
    """Train a single model configuration."""
    model_name = model_config['name']

    if rank == 0:
        print(f"\n{'='*70}")
        print(f"Training: {model_name}")
        print(f"{'='*70}")

    # Setup model
    model = model_config['model'].to(rank)
    model = DDP(model, device_ids=[rank])

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)

    # Tracking
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    history = {
        'train_losses': [],
        'val_losses': [],
        'train_accs': [],
        'val_accs': [],
        'epoch_times': []
    }

    start_time = time.time()

    # Training loop
    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        train_sampler.set_epoch(epoch)

        local_train_loss = 0.0
        local_correct = 0
        local_total = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}",
                    leave=False, disable=(rank != 0))

        for imgs, labels in loop:
            imgs, labels = imgs.to(rank, non_blocking=True), labels.to(
                rank, non_blocking=True)
            labels_on_hot = F.one_hot(labels, num_classes=num_classes).float()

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

        # Sync metrics
        train_loss, train_acc = sync_training_metrics(
            local_train_loss, local_correct, local_total, rank)
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, rank, num_classes)

        epoch_time = time.time() - epoch_start

        # Track metrics
        history['train_losses'].append(train_loss)
        history['val_losses'].append(val_loss)
        history['train_accs'].append(train_acc)
        history['val_accs'].append(val_acc)
        history['epoch_times'].append(epoch_time)

        if rank == 0:
            print(f"Epoch [{epoch+1}/{epochs}] "
                  f"Train: {train_loss:.4f}/{train_acc:.4f} | "
                  f"Val: {val_loss:.4f}/{val_acc:.4f} | "
                  f"Time: {epoch_time:.1f}s")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0

            if rank == 0 and model_config.get('save_path'):
                model_to_save = model.module if hasattr(
                    model, 'module') else model
                torch.save(model_to_save.state_dict(),
                           model_config['save_path'])
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if rank == 0:
                    print(f"Early stopping at epoch {epoch+1}")
                break

        scheduler.step(val_loss)

    total_time = time.time() - start_time

    if rank == 0:
        print(f"\nCompleted in {total_time:.1f}s")
        print(
            f"Best Val Loss: {best_val_loss:.4f} | Best Val Acc: {best_val_acc:.4f}")

    return {
        'name': model_name,
        'history': history,
        'best_val_loss': best_val_loss,
        'best_val_acc': best_val_acc,
        'total_time': total_time
    }


def plot_comparison(results, save_dir='./Results'):
    """Create comprehensive comparison plots."""
    os.makedirs(save_dir, exist_ok=True)

    # Plot 1: Training Loss Comparison
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    for result in results:
        epochs = range(1, len(result['history']['train_losses']) + 1)
        plt.plot(epochs, result['history']['train_losses'],
                 label=result['name'], linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Comparison')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    # Plot 2: Validation Loss Comparison
    plt.subplot(1, 3, 2)
    for result in results:
        epochs = range(1, len(result['history']['val_losses']) + 1)
        plt.plot(epochs, result['history']['val_losses'],
                 label=result['name'], linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Validation Loss Comparison')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    # Plot 3: Validation Accuracy Comparison
    plt.subplot(1, 3, 3)
    for result in results:
        epochs = range(1, len(result['history']['val_accs']) + 1)
        plt.plot(epochs, result['history']['val_accs'],
                 label=result['name'], linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy Comparison')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/training_comparison.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    # Plot 4: Final Performance Bar Chart
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    names = [r['name'] for r in results]
    accs = [r['best_val_acc'] * 100 for r in results]
    colors = plt.cm.viridis(range(len(names)))
    bars = plt.bar(range(len(names)), accs, color=colors)
    plt.xlabel('Model')
    plt.ylabel('Accuracy (%)')
    plt.title('Best Validation Accuracy')
    plt.xticks(range(len(names)), names, rotation=45, ha='right')
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, acc in zip(bars, accs):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)

    plt.subplot(1, 2, 2)
    times = [r['total_time'] / 60 for r in results]
    bars = plt.bar(range(len(names)), times, color=colors)
    plt.xlabel('Model')
    plt.ylabel('Time (minutes)')
    plt.title('Training Time')
    plt.xticks(range(len(names)), names, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')

    for bar, t in zip(bars, times):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{t:.1f}m', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/final_comparison.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n✓ Plots saved to {save_dir}/")


def save_results(results, save_dir='./Results'):
    """Save training results to files."""
    os.makedirs(save_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # Save JSON
    json_data = {
        'timestamp': timestamp,
        'models': []
    }

    for result in results:
        json_data['models'].append({
            'name': result['name'],
            'best_val_acc': result['best_val_acc'],
            'best_val_loss': result['best_val_loss'],
            'total_time': result['total_time'],
            'history': result['history']
        })

    with open(f'{save_dir}/training_results_{timestamp}.json', 'w') as f:
        json.dump(json_data, f, indent=2)

    # Save CSV summary
    with open(f'{save_dir}/summary_{timestamp}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=['model', 'best_val_acc', 'best_val_loss', 'total_time_min'])
        writer.writeheader()
        for result in results:
            writer.writerow({
                'model': result['name'],
                'best_val_acc': f"{result['best_val_acc']:.4f}",
                'best_val_loss': f"{result['best_val_loss']:.4f}",
                'total_time_min': f"{result['total_time']/60:.2f}"
            })

    print(f"✓ Results saved to {save_dir}/")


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

    # Pretrained model paths
    CONTRASTIVE_PATH = "./Models/best_contrastive_IMAGENET-96-FULL-2.pth"
    ROTATIONAL_PATH = "./Models/best_rotational_IMAGENET-96-FULL.pth"
    # ================================================

    # Dataset preparation
    train_dataset, val_dataset = load_dataset(IMG_SIZE, DATA_DIR, 'custom')

    if DATA_PERC < 1.0:
        gen = torch.Generator().manual_seed(7)
        _, down_stream = torch.utils.data.random_split(
            range(len(train_dataset)), [1 - DATA_PERC, DATA_PERC], generator=gen
        )
        train_dataset = Subset(train_dataset, down_stream.indices)

    if rank == 0:
        print(f"\n{'='*70}")
        print(f"BATCH FINE-TUNING COMPARISON")
        print(f"{'='*70}")
        print(f"Training samples: {len(train_dataset)} ({DATA_PERC*100:.0f}%)")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"{'='*70}\n")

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

    # Define model configurations
    model_configs = [
        # Supervised from scratch
        {
            'name': 'Supervised_FromScratch',
            'model': TinyCNN(num_classes=NUM_CLASSES),
            'save_path': './Models/finetuned_supervised_scratch.pth'
        },

        # Contrastive - Frozen
        {
            'name': 'Contrastive_Frozen',
            'model': get_linear_model(CONTRASTIVE_PATH, NUM_CLASSES, type='contrastive', freeze=True),
            'save_path': './Models/finetuned_contrastive_frozen.pth'
        },

        # Contrastive - Unfrozen
        {
            'name': 'Contrastive_Unfrozen',
            'model': get_linear_model(CONTRASTIVE_PATH, NUM_CLASSES, type='contrastive', freeze=False),
            'save_path': './Models/finetuned_contrastive_unfrozen.pth'
        },

        # Rotational - Frozen
        {
            'name': 'Rotational_Frozen',
            'model': get_linear_model(ROTATIONAL_PATH, NUM_CLASSES, type='rotational', freeze=True),
            'save_path': './Models/finetuned_rotational_frozen.pth'
        },

        # Rotational - Unfrozen
        {
            'name': 'Rotational_Unfrozen',
            'model': get_linear_model(ROTATIONAL_PATH, NUM_CLASSES, type='rotational', freeze=False),
            'save_path': './Models/finetuned_rotational_unfrozen.pth'
        },
    ]

    # Train all models
    all_results = []

    for i, config in enumerate(model_configs, 1):
        if rank == 0:
            print(f"\n[{i}/{len(model_configs)}] Starting: {config['name']}")

        result = train_single_model(
            model_config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            train_sampler=train_sampler,
            num_classes=NUM_CLASSES,
            epochs=EPOCHS,
            patience=PATIENCE,
            lr=LR,
            rank=rank
        )

        all_results.append(result)

    # Generate comparison plots and save results (rank 0 only)
    if rank == 0:
        print(f"\n{'='*70}")
        print("GENERATING FINAL COMPARISON")
        print(f"{'='*70}\n")

        # Print summary table
        print(
            f"{'Model':<30} {'Best Val Acc':<15} {'Best Val Loss':<15} {'Time (min)':<12}")
        print("-" * 72)
        for result in all_results:
            print(f"{result['name']:<30} "
                  f"{result['best_val_acc']:<15.4f} "
                  f"{result['best_val_loss']:<15.4f} "
                  f"{result['total_time']/60:<12.2f}")
        print("-" * 72)

        # Find best model
        best_model = max(all_results, key=lambda x: x['best_val_acc'])
        print(f"\n🏆 Best Model: {best_model['name']} "
              f"(Acc: {best_model['best_val_acc']:.4f})")

        # Save results and plots
        plot_comparison(all_results)
        save_results(all_results)

        print(f"\n{'='*70}")
        print("ALL TRAINING COMPLETED")
        print(f"{'='*70}\n")

    cleanup_ddp()


if __name__ == "__main__":
    main()
