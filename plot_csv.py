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
    """Create comprehensive plots from JSON file."""
    os.makedirs(save_dir, exist_ok=True)

    # Load data
    data = load_json_results(json_path)
    results = data['results']
    data_percentages = sorted(
        [float(p) for p in list(results[list(results.keys())[0]].keys())])
    model_names = list(results.keys())

    colors = plt.cm.tab10(range(len(model_names)))

    # Create 2x3 grid
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # Plot 1: Accuracy vs Data Percentage
    ax1 = fig.add_subplot(gs[0, 0])
    for i, model_name in enumerate(model_names):
        accs = [results[model_name][str(dp)]['best_val_acc'] * 100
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
        losses = [results[model_name][str(dp)]['best_val_loss']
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
        times = [results[model_name][str(dp)]['total_time'] / 60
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
    width = 0.8 / len(model_names)

    for i, model_name in enumerate(model_names):
        accs = [results[model_name][str(dp)]['best_val_acc'] * 100
                for dp in data_percentages]
        offset = (i - len(model_names) / 2 + 0.5) * width
        bars = ax4.bar([x + offset for x in x_pos], accs, width,
                       label=model_name, color=colors[i], alpha=0.8)

        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.1f}', ha='center', va='bottom', fontsize=7)

    ax4.set_xlabel('Training Data Percentage', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax4.set_title('Accuracy Comparison by Dataset Size',
                  fontsize=13, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim(0, 100)

    # Plot 5: Learning Curves at 100% data
    ax5 = fig.add_subplot(gs[1, 1])
    for i, model_name in enumerate(model_names):
        history = results[model_name]['1.0']['history']
        epochs = range(1, len(history['val_accs']) + 1)
        ax5.plot(epochs, [acc * 100 for acc in history['val_accs']],
                 linewidth=2.5, label=model_name, color=colors[i])

    ax5.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Validation Accuracy (%)', fontsize=12, fontweight='bold')
    ax5.set_title('Learning Curves (100% Data)',
                  fontsize=13, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)

    # Plot 6: Summary Table
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('tight')
    ax6.axis('off')

    # Save
    filename = Path(json_path).stem
    plt.savefig(f'{save_dir}/{filename}_comprehensive.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    print(
        f"✓ Comprehensive plot saved to {save_dir}/{filename}_comprehensive.png")


def plot_from_csv(csv_path, save_dir='./Plots'):
    """Create plots from CSV file."""
    os.makedirs(save_dir, exist_ok=True)

    # Load data
    results = load_csv_results(csv_path)
    model_names = list(results.keys())
    data_percentages = sorted(list(results[model_names[0]].keys()))

    colors = plt.cm.tab10(range(len(model_names)))

    # Create 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Accuracy vs Data Percentage
    ax = axes[0, 0]
    for i, model_name in enumerate(model_names):
        accs = [results[model_name][dp]['best_val_acc'] * 100
                for dp in data_percentages]
        ax.plot(data_percentages, accs, 'o-', linewidth=2.5, markersize=8,
                label=model_name, color=colors[i])

        for x, y in zip(data_percentages, accs):
            ax.annotate(f'{y:.1f}%', xy=(x, y), xytext=(0, 5),
                        textcoords='offset points', ha='center', fontsize=8)

    ax.set_xlabel('Training Data Percentage', fontsize=12, fontweight='bold')
    ax.set_ylabel('Best Validation Accuracy (%)',
                  fontsize=12, fontweight='bold')
    ax.set_title('Accuracy vs Dataset Size', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)
    ax.set_xticks(data_percentages)
    ax.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])

    # Plot 2: Loss vs Data Percentage
    ax = axes[0, 1]
    for i, model_name in enumerate(model_names):
        losses = [results[model_name][dp]['best_val_loss']
                  for dp in data_percentages]
        ax.plot(data_percentages, losses, 'o-', linewidth=2.5, markersize=8,
                label=model_name, color=colors[i])

    ax.set_xlabel('Training Data Percentage', fontsize=12, fontweight='bold')
    ax.set_ylabel('Best Validation Loss', fontsize=12, fontweight='bold')
    ax.set_title('Loss vs Dataset Size', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(data_percentages)
    ax.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])

    # Plot 3: Training Time vs Data Percentage
    ax = axes[1, 0]
    for i, model_name in enumerate(model_names):
        times = [results[model_name][dp]['total_time_min']
                 for dp in data_percentages]
        ax.plot(data_percentages, times, 'o-', linewidth=2.5, markersize=8,
                label=model_name, color=colors[i])

    ax.set_xlabel('Training Data Percentage', fontsize=12, fontweight='bold')
    ax.set_ylabel('Training Time (minutes)', fontsize=12, fontweight='bold')
    ax.set_title('Training Time vs Dataset Size',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(data_percentages)
    ax.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])

    # Plot 4: Bar Chart Comparison
    ax = axes[1, 1]
    x_pos = range(len(data_percentages))
    width = 0.8 / len(model_names)

    for i, model_name in enumerate(model_names):
        accs = [results[model_name][dp]['best_val_acc'] * 100
                for dp in data_percentages]
        offset = (i - len(model_names) / 2 + 0.5) * width
        bars = ax.bar([x + offset for x in x_pos], accs, width,
                      label=model_name, color=colors[i], alpha=0.8)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Training Data Percentage', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Accuracy Comparison by Dataset Size',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'{int(p*100)}%' for p in data_percentages])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 100)

    plt.tight_layout()

    # Save
    filename = Path(csv_path).stem
    plt.savefig(f'{save_dir}/{filename}_plots.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Plots saved to {save_dir}/{filename}_plots.png")


def plot_comparison_table(csv_path, save_dir='./Plots'):
    """Create a detailed comparison table."""
    os.makedirs(save_dir, exist_ok=True)

    results = load_csv_results(csv_path)
    model_names = list(results.keys())
    data_percentages = sorted(list(results[model_names[0]].keys()))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')

    # Create table data
    headers = ['Model', 'Data %', 'Samples',
               'Val Acc', 'Val Loss', 'Time (min)']
    table_data = [headers]

    for model_name in model_names:
        for i, dp in enumerate(data_percentages):
            res = results[model_name][dp]
            row = [
                model_name if i == 0 else '',
                f'{int(dp*100)}%',
                str(res['n_samples']),
                f"{res['best_val_acc']:.4f}",
                f"{res['best_val_loss']:.4f}",
                f"{res['total_time_min']:.2f}"
            ]
            table_data.append(row)

    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.25, 0.12, 0.12, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Alternate row colors
    for i in range(1, len(table_data)):
        model_idx = (i - 1) // len(data_percentages)
        for j in range(len(headers)):
            if model_idx % 2 == 0:
                table[(i, j)].set_facecolor('#E7E6E6')

    plt.title('Complete Results Summary',
              fontsize=14, fontweight='bold', pad=20)

    filename = Path(csv_path).stem
    plt.savefig(f'{save_dir}/{filename}_table.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Table saved to {save_dir}/{filename}_table.png")


def process_results_directory(results_dir='./Results', plots_dir='./Plots'):
    """Process all JSON and CSV files in a directory."""
    results_path = Path(results_dir)

    if not results_path.exists():
        print(f"❌ Directory {results_dir} not found!")
        return

    json_files = list(results_path.glob('*.json'))
    csv_files = list(results_path.glob('*.csv'))

    if not json_files and not csv_files:
        print(f"❌ No JSON or CSV files found in {results_dir}")
        return

    print(f"\n{'='*70}")
    print(f"PROCESSING RESULTS FROM {results_dir}")
    print(f"{'='*70}\n")

    # Process JSON files
    for json_file in json_files:
        print(f"\n📊 Processing JSON: {json_file.name}")
        try:
            plot_from_json(str(json_file), save_dir=plots_dir)
        except Exception as e:
            print(f"❌ Error processing {json_file.name}: {e}")

    # Process CSV files
    for csv_file in csv_files:
        print(f"\n📊 Processing CSV: {csv_file.name}")
        try:
            plot_from_csv(str(csv_file), save_dir=plots_dir)
            plot_comparison_table(str(csv_file), save_dir=plots_dir)
        except Exception as e:
            print(f"❌ Error processing {csv_file.name}: {e}")

    print(f"\n{'='*70}")
    print(f"COMPLETED - All plots saved to {plots_dir}")
    print(f"{'='*70}\n")


# =============================================================================
# USAGE EXAMPLES
# =============================================================================

if __name__ == "__main__":
    # print("\n### Automatically processing all results ###")
    # process_results_directory(results_dir='./Results', plots_dir='./Plots')

    # Process a specific JSON file
    plot_from_json(
        json_path='./Results/resnet-18_vs_ssl_20260129_102535.json',
        save_dir='./Plots'
    )

    # Process a specific CSV file
    plot_from_csv(
        csv_path='./Results/resnet-18_vs_ssl_20260129_102535.csv',
        save_dir='./Plots'
    )
