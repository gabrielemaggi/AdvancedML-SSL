import json
import csv
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path


def load_json_results(json_path):
    """Load results from JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def load_csv_results(csv_path):
    """Load results from CSV file."""
    results = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            model = row['model']
            data_perc = float(row['data_percentage'])

            if model not in results:
                results[model] = {}

            results[model][data_perc] = {
                'n_samples': int(row['n_samples']),
                'best_val_acc': float(row['best_val_acc']),
                'best_val_loss': float(row['best_val_loss']),
                'total_time_min': float(row['total_time_min'])
            }
    return results


def plot_from_json(json_path, save_dir='./Plots'):
    """Create comprehensive plots from JSON file, handling full dataset only."""
    os.makedirs(save_dir, exist_ok=True)
    data = load_json_results(json_path)
    results = data['results']
    model_names = list(results.keys())

    # Safely get data percentages
    first_model = model_names[0]
    data_percentages = sorted([float(p) for p in results[first_model].keys()])
    is_full_data = len(data_percentages) == 1 and data_percentages[0] == 1.0

    colors = plt.cm.tab10(range(len(model_names)))
    fig = plt.figure(figsize=(18, 12))
    # Increased hspace for rotated labels
    gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.3)

    # --- Plot 1: Accuracy vs Data Percentage ---
    ax1 = fig.add_subplot(gs[0, 0])
    if is_full_data:
        for i, model_name in enumerate(model_names):
            acc = results[model_name]['1.0']['best_val_acc'] * 100
            ax1.plot([1.0], [acc], 'o', markersize=10,
                     label=model_name, color=colors[i])
            ax1.annotate(f'{acc:.1f}%', xy=(1.0, acc), xytext=(0, 10),
                         textcoords='offset points', ha='center', fontsize=9, fontweight='bold')
        ax1.set_xlabel('Full Dataset', fontsize=12, fontweight='bold')
        ax1.set_xticks([1.0])
        ax1.set_xticklabels(['Full Dataset'])
        ax1.set_xlim(0.9, 1.1)
    else:
        for i, model_name in enumerate(model_names):
            accs = [results[model_name]
                    [str(dp)]['best_val_acc'] * 100 for dp in data_percentages]
            ax1.plot(data_percentages, accs, 'o-', linewidth=2.5,
                     markersize=8, label=model_name, color=colors[i])
            for x, y in zip(data_percentages, accs):
                ax1.annotate(f'{y:.1f}%', xy=(x, y), xytext=(0, 5),
                             textcoords='offset points', ha='center', fontsize=8)
        ax1.set_xlabel('Training Data Percentage',
                       fontsize=12, fontweight='bold')
        ax1.set_xticks(data_percentages)
        ax1.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])

    ax1.set_ylabel('Best Validation Accuracy (%)',
                   fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy vs Dataset Size', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10, loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 105)

    # --- Plot 2: Loss Comparison ---
    ax2 = fig.add_subplot(gs[0, 1])
    if is_full_data:
        losses = [results[model_name]['1.0']['best_val_loss']
                  for model_name in model_names]
        x_pos = range(len(model_names))
        bars = ax2.bar(x_pos, losses, width=0.6, color=colors, alpha=0.8)

        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.4f}', ha='center', va='bottom', fontsize=9)

        ax2.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax2.set_xticks(x_pos)
        # ROTATION ADDED HERE
        ax2.set_xticklabels(model_names, rotation=45, ha='right')
    else:
        for i, model_name in enumerate(model_names):
            losses = [results[model_name]
                      [str(dp)]['best_val_loss'] for dp in data_percentages]
            ax2.plot(data_percentages, losses, 'o-', linewidth=2.5,
                     markersize=8, label=model_name, color=colors[i])
        ax2.set_xlabel('Training Data Percentage',
                       fontsize=12, fontweight='bold')
        ax2.set_xticks(data_percentages)
        ax2.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])

    ax2.set_ylabel('Best Validation Loss', fontsize=12, fontweight='bold')
    ax2.set_title('Loss vs Dataset Size', fontsize=13, fontweight='bold')
    if not is_full_data:
        ax2.legend(fontsize=10, loc='upper right')
    ax2.grid(True, alpha=0.3)

    # --- Plot 3: Training Time Comparison ---
    ax3 = fig.add_subplot(gs[0, 2])
    if is_full_data:
        times = [results[model_name]['1.0']['total_time'] /
                 60 for model_name in model_names]
        x_pos = range(len(model_names))
        bars = ax3.bar(x_pos, times, width=0.6, color=colors, alpha=0.8)

        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.1f}m', ha='center', va='bottom', fontsize=9)

        ax3.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax3.set_xticks(x_pos)
        # ROTATION ADDED HERE
        ax3.set_xticklabels(model_names, rotation=45, ha='right')
    else:
        for i, model_name in enumerate(model_names):
            times = [results[model_name]
                     [str(dp)]['total_time'] / 60 for dp in data_percentages]
            ax3.plot(data_percentages, times, 'o-', linewidth=2.5,
                     markersize=8, label=model_name, color=colors[i])
        ax3.set_xlabel('Training Data Percentage',
                       fontsize=12, fontweight='bold')
        ax3.set_xticks(data_percentages)
        ax3.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])

    ax3.set_ylabel('Training Time (minutes)', fontsize=12, fontweight='bold')
    ax3.set_title('Training Time vs Dataset Size',
                  fontsize=13, fontweight='bold')
    if not is_full_data:
        ax3.legend(fontsize=10, loc='upper left')
    ax3.grid(True, alpha=0.3)

    # --- Plot 4: Bar Chart - Best Accuracy ---
    ax4 = fig.add_subplot(gs[1, 0])
    if is_full_data:
        accs = [results[m]['1.0']['best_val_acc'] * 100 for m in model_names]
        x_pos = range(len(model_names))
        bars = ax4.bar(x_pos, accs, width=0.6, color=colors, alpha=0.8)

        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.1f}', ha='center', va='bottom', fontsize=9)

        ax4.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax4.set_xticks(x_pos)
        # ROTATION ADDED HERE
        ax4.set_xticklabels(model_names, rotation=45, ha='right')
    else:
        x_pos = np.arange(len(data_percentages))
        width = 0.8 / len(model_names)
        for i, model_name in enumerate(model_names):
            accs = [results[model_name]
                    [str(dp)]['best_val_acc'] * 100 for dp in data_percentages]
            offset = (i - len(model_names) / 2 + 0.5) * width
            bars = ax4.bar(x_pos + offset, accs, width,
                           label=model_name, color=colors[i], alpha=0.8)
            for bar in bars:
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width() / 2., height,
                         f'{height:.0f}', ha='center', va='bottom', fontsize=6)

        ax4.set_xlabel('Training Data Percentage',
                       fontsize=12, fontweight='bold')
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])
        ax4.legend(fontsize=9)

    ax4.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax4.set_title('Accuracy Comparison', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim(0, 105)

    # --- Plot 5: Learning Curves ---
    ax5 = fig.add_subplot(gs[1, 1])
    for i, model_name in enumerate(model_names):
        history = results[model_name]['1.0']['history']
        epochs = range(1, len(history['val_accs']) + 1)
        ax5.plot(epochs, [acc * 100 for acc in history['val_accs']],
                 linewidth=2, label=model_name, color=colors[i])

    ax5.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Validation Accuracy (%)', fontsize=12, fontweight='bold')
    ax5.set_title('Learning Curves (Full Dataset)',
                  fontsize=13, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)

    # --- Plot 6: Summary Table ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')

    filename = Path(json_path).stem
    plt.savefig(f'{save_dir}/{filename}_comprehensive.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(
        f"✓ Comprehensive plot saved to {save_dir}/{filename}_comprehensive.png")


def plot_from_csv(csv_path, save_dir='./Plots'):
    """Create plots from CSV file, robust to single data split."""
    os.makedirs(save_dir, exist_ok=True)
    results = load_csv_results(csv_path)
    model_names = list(results.keys())
    data_percentages = sorted(list(results[model_names[0]].keys()))

    colors = plt.cm.tab10(range(len(model_names)))
    is_single_split = len(data_percentages) == 1

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))  # Increased Height
    plt.subplots_adjust(hspace=0.4, wspace=0.3)  # Adjust spacing

    # 1. Accuracy Line/Dot
    ax = axes[0, 0]
    for i, model_name in enumerate(model_names):
        accs = [results[model_name][dp]['best_val_acc']
                * 100 for dp in data_percentages]
        ax.plot(data_percentages, accs, 'o-', linewidth=2.5,
                markersize=8, label=model_name, color=colors[i])
        for x, y in zip(data_percentages, accs):
            ax.annotate(f'{y:.1f}%', xy=(x, y), xytext=(0, 5),
                        textcoords='offset points', ha='center', fontsize=8)

    ax.set_title('Accuracy vs Dataset Size', fontweight='bold')
    ax.set_ylabel('Accuracy (%)')
    if is_single_split:
        ax.set_xticks(data_percentages)
        ax.set_xlim(data_percentages[0] - 0.1, data_percentages[0] + 0.1)
    else:
        ax.set_xticks(data_percentages)
    ax.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Loss Line/Dot
    ax = axes[0, 1]
    for i, model_name in enumerate(model_names):
        losses = [results[model_name][dp]['best_val_loss']
                  for dp in data_percentages]
        ax.plot(data_percentages, losses, 'o-', linewidth=2.5,
                markersize=8, label=model_name, color=colors[i])

    ax.set_title('Loss vs Dataset Size', fontweight='bold')
    ax.set_ylabel('Loss')
    if is_single_split:
        ax.set_xticks(data_percentages)
        ax.set_xlim(data_percentages[0] - 0.1, data_percentages[0] + 0.1)
    else:
        ax.set_xticks(data_percentages)
    ax.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])
    ax.grid(True, alpha=0.3)

    # 3. Time
    ax = axes[1, 0]
    for i, model_name in enumerate(model_names):
        times = [results[model_name][dp]['total_time_min']
                 for dp in data_percentages]
        ax.plot(data_percentages, times, 'o-', linewidth=2.5,
                markersize=8, label=model_name, color=colors[i])

    ax.set_title('Training Time', fontweight='bold')
    ax.set_ylabel('Minutes')
    if is_single_split:
        ax.set_xticks(data_percentages)
        ax.set_xlim(data_percentages[0] - 0.1, data_percentages[0] + 0.1)
    else:
        ax.set_xticks(data_percentages)
    ax.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])
    ax.grid(True, alpha=0.3)

    # 4. Bar Chart Comparison
    ax = axes[1, 1]
    x_pos = np.arange(len(data_percentages))
    width = 0.8 / len(model_names)

    for i, model_name in enumerate(model_names):
        accs = [results[model_name][dp]['best_val_acc']
                * 100 for dp in data_percentages]
        offset = (i - len(model_names) / 2 + 0.5) * width
        bars = ax.bar(x_pos + offset, accs, width,
                      label=model_name, color=colors[i], alpha=0.8)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=8)

    ax.set_title('Accuracy Comparison', fontweight='bold')
    ax.set_xticks(x_pos)

    # ROTATION logic for CSV plots if needed, though usually this is percentage data
    # If this axis represents Data %, rotation isn't usually needed.
    # However, if you want to rotate it anyway:
    ax.set_xticklabels(
        [f'{int(p*100)}%' for p in data_percentages], rotation=45, ha='right')

    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)

    filename = Path(csv_path).stem
    plt.savefig(f'{save_dir}/{filename}_plots.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Plots saved to {save_dir}/{filename}_plots.png")


if __name__ == "__main__":
    plot_from_json(
        json_path='./Results/resnet-18_vs_ssl_20260129_102535.json',
        save_dir='./Plots'
    )
    plot_from_csv(
        csv_path='./Results/resnet-18_vs_ssl_20260129_102535.csv',
        save_dir='./Plots'
    )
