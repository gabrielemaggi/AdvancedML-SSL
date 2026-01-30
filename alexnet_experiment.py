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


def plot_comparison(results_by_model, data_percentages, save_dir='./Results'):
    """Create comprehensive comparison plots."""
    os.makedirs(save_dir, exist_ok=True)

    model_names = list(results_by_model.keys())
    colors = plt.cm.tab10(range(len(model_names)))

    # Create 2x3 grid
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # Plot 1: Accuracy vs Data Percentage
    ax1 = fig.add_subplot(gs[0, 0])
    for i, model_name in enumerate(model_names):
        accs = [results_by_model[model_name][dp]['best_val_acc'] * 100
                for dp in data_percentages]
        ax1.plot(data_percentages, accs, 'o-', linewidth=2.5, markersize=8,
                 label=model_name, color=colors[i])

        for x, y in zip(data_percentages, accs):
            ax1.annotate(f'{y:.1f}%', xy=(x, y), xytext=(0, 5),
                         textcoords='offset points', ha='center', fontsize=8)

    ax1.set_xlabel('Training Data Percentage', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Best Validation Accuracy (%)',
                   fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy vs Dataset Size', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10, loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    ax1.set_xticks(data_percentages)
    ax1.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])

    # Plot 2: Loss vs Data Percentage
    ax2 = fig.add_subplot(gs[0, 1])
    for i, model_name in enumerate(model_names):
        losses = [results_by_model[model_name][dp]['best_val_loss']
                  for dp in data_percentages]
        ax2.plot(data_percentages, losses, 'o-', linewidth=2.5, markersize=8,
                 label=model_name, color=colors[i])

    ax2.set_xlabel('Training Data Percentage', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Best Validation Loss', fontsize=12, fontweight='bold')
    ax2.set_title('Loss vs Dataset Size', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10, loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(data_percentages)
    ax2.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])

    # Plot 3: Training Time vs Data Percentage
    ax3 = fig.add_subplot(gs[0, 2])
    for i, model_name in enumerate(model_names):
        times = [results_by_model[model_name][dp]['total_time'] / 60
                 for dp in data_percentages]
        ax3.plot(data_percentages, times, 'o-', linewidth=2.5, markersize=8,
                 label=model_name, color=colors[i])

    ax3.set_xlabel('Training Data Percentage', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Training Time (minutes)', fontsize=12, fontweight='bold')
    ax3.set_title('Training Time vs Dataset Size',
                  fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10, loc='upper left')
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(data_percentages)
    ax3.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])

    # Plot 4: Bar Chart - Best Accuracy at Each Data %
    ax4 = fig.add_subplot(gs[1, 0])
    x_pos = range(len(data_percentages))
    width = 0.25

    for i, model_name in enumerate(model_names):
        accs = [results_by_model[model_name][dp]['best_val_acc'] * 100
                for dp in data_percentages]
        offset = (i - len(model_names) / 2 + 0.5) * width
        bars = ax4.bar([x + offset for x in x_pos], accs, width,
                       label=model_name, color=colors[i], alpha=0.8)

        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.1f}', ha='center', va='bottom', fontsize=8)

    ax4.set_xlabel('Training Data Percentage', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax4.set_title('Accuracy Comparison by Dataset Size',
                  fontsize=13, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim(0, 100)

    # Plot 5: Learning Curves at 100% data
    ax5 = fig.add_subplot(gs[1, 1])
    for i, model_name in enumerate(model_names):
        history = results_by_model[model_name][1.0]['history']
        epochs = range(1, len(history['val_accs']) + 1)
        ax5.plot(epochs, [acc * 100 for acc in history['val_accs']],
                 linewidth=2.5, label=model_name, color=colors[i])

    ax5.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Validation Accuracy (%)', fontsize=12, fontweight='bold')
    ax5.set_title('Learning Curves (100% Data)',
                  fontsize=13, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)

    # Plot 6: Final Summary Table
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('tight')
    ax6.axis('off')

    # Create summary table
    table_data = [['Model', 'Best Acc\n(100%)', 'Best Acc\n(10%)', 'Gain']]
    for model_name in model_names:
        acc_100 = results_by_model[model_name][1.0]['best_val_acc'] * 100
        acc_10 = results_by_model[model_name][0.1]['best_val_acc'] * 100
        gain = acc_100 - acc_10
        table_data.append([
            model_name,
            f'{acc_100:.1f}%',
            f'{acc_10:.1f}%',
            f'+{gain:.1f}%'
        ])

    table = ax6.table(cellText=table_data, cellLoc='center', loc='center',
                      colWidths=[0.4, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style header row
    for i in range(4):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Alternate row colors
    for i in range(1, len(table_data)):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E7E6E6')

    ax6.set_title('Summary: 100% vs 10% Data',
                  fontsize=13, fontweight='bold', pad=20)

    plt.savefig(f'{save_dir}/resnet-18_vs_ssl_comparison.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    print(
        f"✓ Comparison plot saved to {save_dir}/resnet-18_vs_ssl_comparison.png")


def save_results(results_by_model, data_percentages, full_dataset_size, save_dir='./Results'):
    """Save comparison results to files."""
    os.makedirs(save_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    # Save JSON
    json_data = {
        'timestamp': timestamp,
        'full_dataset_size': full_dataset_size,
        'data_percentages': [float(dp) for dp in data_percentages],
        'results': {}
    }

    for model_name, results_by_perc in results_by_model.items():
        json_data['results'][model_name] = {}
        for data_perc, result in results_by_perc.items():
            json_data['results'][model_name][str(data_perc)] = {
                'percentage': data_perc,
                'n_samples': int(full_dataset_size * data_perc),
                'best_val_acc': result['best_val_acc'],
                'best_val_loss': result['best_val_loss'],
                'total_time': result['total_time'],
                'history': result['history']
            }

    with open(f'{save_dir}/resnet-18_vs_ssl_{timestamp}.json', 'w') as f:
        json.dump(json_data, f, indent=2)

    # Save CSV
    with open(f'{save_dir}/resnet-18_vs_ssl_{timestamp}.csv', 'w', newline='') as f:
        fieldnames = ['model', 'data_percentage', 'n_samples',
                      'best_val_acc', 'best_val_loss', 'total_time_min']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for model_name, results_by_perc in results_by_model.items():
            for data_perc in sorted(results_by_perc.keys()):
                result = results_by_perc[data_perc]
                writer.writerow({
                    'model': model_name,
                    'data_percentage': f"{data_perc:.2f}",
                    'n_samples': int(full_dataset_size * data_perc),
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
    IMG_SIZE = 96

    # Pretrained model paths
    CONTRASTIVE_PATH = "./Models/best_contrastive_IMAGENET-96-FULL-2.pth"
    ROTATIONAL_PATH = "./Models/best_rotational_IMAGENET-96-FULL.pth"

    # Data percentages to test
    DATA_PERCENTAGES = [1.0]
    # ================================================

    """
    # Dataset preparation
    train_dataset_full, val_dataset = load_dataset(
        IMG_SIZE, DATA_DIR, 'custom')

    if rank == 0:
        print(f"\n{'='*70}")
        print(f"resnet-18 vs SELF-SUPERVISED COMPARISON")
        print(f"{'='*70}")
        print(f"Full training samples: {len(train_dataset_full)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(
            f"Testing data percentages: {[f'{int(p*100)}%' for p in DATA_PERCENTAGES]}")
        print(f"{'='*70}\n")

    # Validation loader (same for all experiments)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE_PER_GPU, sampler=val_sampler,
        num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )
    """
    # Define model templates
    model_templates = {
        'resnet-18_Frozen': lambda: create_AlexNet(NUM_CLASSES, pretrained=True, freeze=True),
        'resnet-18_Unfrozen': lambda: create_AlexNet(NUM_CLASSES, pretrained=True, freeze=False),
        'Contrastive_Unfrozen': lambda: get_linear_model(CONTRASTIVE_PATH, NUM_CLASSES, type='contrastive', freeze=False),
        'Rotational_Unfrozen': lambda: get_linear_model(ROTATIONAL_PATH, NUM_CLASSES, type='rotational', freeze=False),
    }

    # Store all results: {model_name: {data_perc: result}}
    results_by_model = {name: {} for name in model_templates.keys()}

    total_experiments = len(model_templates) * len(DATA_PERCENTAGES)
    experiment_count = 0

    # Run experiments for each model and data percentage
    for model_name, model_fn in model_templates.items():
        is_resnet18 = 'resnet-18' in model_name

        # Reload dataset with specific transforms for ResNet-18
        current_train_full, current_val = load_dataset(
            IMG_SIZE,
            DATA_DIR,
            'custom',
            preprocess="resnet-18" if is_resnet18 else None
        )

        # Update val_loader for this specific model type
        val_sampler = DistributedSampler(current_val, shuffle=False)
        val_loader = DataLoader(
            current_val, batch_size=BATCH_SIZE_PER_GPU, sampler=val_sampler,
            num_workers=4, pin_memory=True, persistent_workers=True
        )

        for data_perc in DATA_PERCENTAGES:
            experiment_count += 1

            if rank == 0:
                print(f"\n{'='*70}")
                print(f"Experiment [{experiment_count}/{total_experiments}]")
                print(f"Model: {model_name} | Data: {int(data_perc*100)}%")
                print(f"{'='*70}")

            # Create dataset subset
            if data_perc < 1.0:
                gen = torch.Generator().manual_seed(7)
                _, subset_indices = torch.utils.data.random_split(
                    range(len(current_train_full)),
                    [1 - data_perc, data_perc],
                    generator=gen
                )
                train_dataset = Subset(
                    current_train_full, subset_indices.indices)
            else:
                train_dataset = current_train_full

            if rank == 0:
                print(f"Training samples: {len(train_dataset)}")

            # Create data loader
            train_sampler = DistributedSampler(train_dataset, shuffle=True)
            train_loader = DataLoader(
                train_dataset, batch_size=BATCH_SIZE_PER_GPU,
                sampler=train_sampler,
                num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2
            )

            # Train model
            config = {
                'name': f'{model_name}_{int(data_perc*100)}pct',
                'model': model_fn(),
                'save_path': f'./Models/{model_name.lower()}_{int(data_perc*100)}pct.pth'
            }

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

            results_by_model[model_name][data_perc] = result

    # ==================== FINAL REPORTING ====================
    if rank == 0:
        print(f"\n{'='*70}")
        print("FINAL RESULTS: RESNET-18 vs SELF-SUPERVISED")
        print(f"{'='*70}\n")

        # Print results for each model
        for model_name in model_templates.keys():
            print(f"\n{'='*70}")
            print(f"Model: {model_name}")
            print(f"{'='*70}")
            print(
                f"{'Data %':<10} {'Samples':<10} {'Val Acc':<12} {'Val Loss':<12} {'Time (min)':<12}")
            print("-" * 70)

            for data_perc in DATA_PERCENTAGES:
                result = results_by_model[model_name][data_perc]
                n_samples = int(len(train_dataset_full) * data_perc)
                print(f"{int(data_perc*100):<10} "
                      f"{n_samples:<10} "
                      f"{result['best_val_acc']:.4f}      "
                      f"{result['best_val_loss']:.4f}      "
                      f"{result['total_time']/60:.2f}")
            print("-" * 70)

        # Comparison table
        print(f"\n{'='*70}")
        print("SUMMARY: BEST ACCURACY COMPARISON")
        print(f"{'='*70}")
        print(f"{'Data %':<15} {'resnet-18_Frozen':<20} {'resnet-18_Unfrozen':<20} "
              f"{'Contrastive':<20} {'Rotational':<20}")
        print("-" * 95)

        for data_perc in DATA_PERCENTAGES:
            row = f"{int(data_perc*100):<15}"
            for model_name in model_templates.keys():
                acc = results_by_model[model_name][data_perc]['best_val_acc']
                row += f"{acc:.4f}              "
            print(row)
        print("-" * 95)

        # Best model per data percentage
        print(f"\n{'='*70}")
        print("BEST MODEL FOR EACH DATA PERCENTAGE")
        print(f"{'='*70}")
        print(f"{'Data %':<15} {'Best Model':<30} {'Accuracy':<15}")
        print("-" * 70)

        for data_perc in DATA_PERCENTAGES:
            best_model = max(model_templates.keys(),
                             key=lambda m: results_by_model[m][data_perc]['best_val_acc'])
            best_acc = results_by_model[best_model][data_perc]['best_val_acc']
            print(f"{int(data_perc*100):<15} {best_model:<30} {best_acc:.4f}")
        print("-" * 70)

        # Save results
        save_results(results_by_model, DATA_PERCENTAGES,
                     len(train_dataset_full))
        plot_comparison(results_by_model, DATA_PERCENTAGES)

        print(f"\n{'='*70}")
        print("COMPARISON ANALYSIS COMPLETED")
        print(f"{'='*70}\n")

    cleanup_ddp()


if __name__ == "__main__":
    main()
