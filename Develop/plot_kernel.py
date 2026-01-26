import torch
import matplotlib.pyplot as plt
from model import *
from dataset import *


def plot_kernels(model, n=16, cmap='gray'):
    """
    Plots the first n kernels of the first convolutional layer of a loaded model.
    """
    # Find the first convolutional layer
    conv_layer = None
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv2d):
            conv_layer = layer
            break

    if conv_layer is None:
        print("No Conv2d layer found in the model.")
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
        # If input channels > 1 (e.g., RGB), we take the mean or just the first channel
        # Here we take the first channel for simplicity
        img = kernels[i][0]

        # Normalize for better visualization
        img = (img - img.min()) / (img.max() - img.min())

        axes[i].imshow(img, cmap=cmap)
        axes[i].axis('off')
        axes[i].set_title(f'Filter {i}')

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()
    plt.savefig(f"kernels_{CHECKPOINT_PATH}.png")


CHECKPOINT_PATH = "best_contrastive_model_IMAGENET-64-FULL.pth"
model = ContrastiveCNN()
state_dict = torch.load(CHECKPOINT_PATH)
model.load_state_dict(state_dict)

plot_kernels(model)
