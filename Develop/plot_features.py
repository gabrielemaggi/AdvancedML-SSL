import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from model import *
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

NUM_CLASSES = 10 # Changed to 10 for CIFAR10
IMG_SIZE = 32
CHECKPOINT_PATH = "finetuned_1.0_model_best.pth" # "best_contrastive_model_SUPERVISED.pth"

model = get_pretrained_tinyalex_model(CHECKPOINT_PATH, NUM_CLASSES)
model = model.to(device)
model.eval()
print(model)
# 4. Data Loading
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

full_train_data = datasets.CIFAR10(root="../dataset/", train=True, download=True, transform=transform)

# Split logic
dataset_size = len(full_train_data)
train_size = int(0.8 * dataset_size)
val_size = dataset_size - train_size
train_dataset, val_dataset = torch.utils.data.random_split(
    full_train_data, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# IMPORTANT: Use a DataLoader to get batches
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# 5. Feature Extraction Setup
features_list = []
labels_list = []

def hook_fn(module, input, output):
    # output: (Batch, 256, 4, 4) -> (Batch, 4096)
    flattened = torch.flatten(output, 1)
    features_list.append(flattened.detach().cpu().numpy())

# Attach hook to the last MaxPool layer of the backbone
# handle = model.backbone[10].register_forward_hook(hook_fn)
handle = model.features[10].register_forward_hook(hook_fn)

# 6. Run Inference
print("Extracting features...")
with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        model(images)
        labels_list.append(labels.numpy())

        # Collect ~3000 samples for visualization
        current_total = np.concatenate(features_list).shape[0]
        if current_total >= 3000:
            break

handle.remove()

# 7. Dimensionality Reduction
X = np.concatenate(features_list)
y = np.concatenate(labels_list)

# Trim X and y to match exactly (in case batch size exceeds 3000)
X = X[:3000]
y = y[:3000]

print(f"Reducing dimensions for {X.shape[0]} samples...")
X_pca = PCA(n_components=50, random_state=42).fit_transform(X)
X_tsne = TSNE(n_components=2, perplexity=40, init='pca', random_state=42).fit_transform(X_pca)

# 8. Plotting
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='tab10', s=10, alpha=0.8)
legend1 = plt.legend(*scatter.legend_elements(), title="Classes")
plt.gca().add_artist(legend1)
plt.title("t-SNE of TinyAlexNet Features (Contrastive Backbone)")
plt.savefig(f"feature_space_{CHECKPOINT_PATH}.png")
plt.show()
