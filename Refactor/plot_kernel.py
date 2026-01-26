import torch
import matplotlib.pyplot as plt
from model import *
from dataset import *


def plot_kernels(model, model_name="model", n=16, cmap='gray', save=True):
    """
    Plots the first n kernels of the first convolutional layer of a loaded model.

    Args:
        model: The model to visualize
        model_name: Name for the plot title and filename
        n: Number of kernels to plot
        cmap: Colormap for visualization
        save: Whether to save the figure
    """
    # Find the first convolutional layer
    conv_layer = None
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            conv_layer = layer
            break

    if conv_layer is None:
        print(f"No Conv2d layer found in {model_name}.")
        return

    # Extract weights: [out_channels, in_channels, H, W]
    kernels = conv_layer.weight.data.cpu()

    # Limit n to the number of available filters
    n = min(n, kernels.shape[0])

    # Calculate grid size
    rows = int(n**0.5)
    cols = (n // rows) + (1 if n % rows > 0 else 0)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flatten()

    for i in range(n):
        # If input channels > 1 (e.g., RGB), we take the first channel
        img = kernels[i][0]

        # Normalize for better visualization
        img = (img - img.min()) / (img.max() - img.min())

        axes[i].imshow(img, cmap=cmap)
        axes[i].axis('off')
        axes[i].set_title(f'Filter {i}')

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.suptitle(f'Kernels: {model_name}', fontsize=16)
    plt.tight_layout()

    if save:
        plt.savefig(f"kernels_{model_name}.png", dpi=150, bbox_inches='tight')
        print(f"Saved: kernels_{model_name}.png")

    plt.show()
    plt.close()


def load_and_plot_model(checkpoint_path, model_class=ContrastiveCNN, n=16, cmap='gray'):
    """
    Load a single model and plot its kernels.

    Args:
        checkpoint_path: Path to the checkpoint file
        model_class: The model class to instantiate
        n: Number of kernels to plot
        cmap: Colormap for visualization
    """
    try:
        model = model_class()
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict)
        model.eval()

        # Extract a clean name from the checkpoint path
        model_name = checkpoint_path.replace(
            '.pth', '').replace('best_contrastive_model_', '')

        plot_kernels(model, model_name=model_name, n=n, cmap=cmap)

    except Exception as e:
        print(f"Error loading {checkpoint_path}: {e}")


def batch_plot_models(checkpoint_paths, model_class=ContrastiveCNN, n=16, cmap='gray'):
    """
    Load and plot kernels for multiple models.

    Args:
        checkpoint_paths: List of checkpoint file paths
        model_class: The model class to instantiate
        n: Number of kernels to plot per model
        cmap: Colormap for visualization
    """
    print(f"Processing {len(checkpoint_paths)} models...\n")

    for i, checkpoint_path in enumerate(checkpoint_paths, 1):
        print(f"[{i}/{len(checkpoint_paths)}] Processing: {checkpoint_path}")
        load_and_plot_model(checkpoint_path, model_class, n, cmap)
        print()

    print("All models processed!")


if __name__ == "__main__":

    # CHECKPOINT_PATH = "best_contrastive_model_IMAGENET-64-FULL.pth"
    # load_and_plot_model(CHECKPOINT_PATH)

    # Option 2: Multiple models
    MODEL_PATHS = [
        "best_contrastive_model_IMAGENET-64-FULL.pth",
        "best_contrastive_model_CIFAR10.pth",
        "best_contrastive_model_MNIST.pth",
    ]
    batch_plot_models(MODEL_PATHS, n=16, cmap='gray')

    # Option 3: With different settings for each model
    models_config = [
        {"path": "best_contrastive_model_IMAGENET-64-FULL.pth",
            "n": 16, "cmap": "viridis"},
        {"path": "best_contrastive_model_CIFAR10.pth", "n": 25, "cmap": "gray"},
    ]

    for config in models_config:
        load_and_plot_model(
            config["path"],
            n=config.get("n", 16),
            cmap=config.get("cmap", "gray")
        )
