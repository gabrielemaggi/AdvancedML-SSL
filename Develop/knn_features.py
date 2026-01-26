import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from model import *
from dataset import *


def plot_grid_queries(query_indices, neighbor_indices_list, k, dataset):
    n_queries = len(query_indices)
    fig, axes = plt.subplots(n_queries, k + 1, figsize=(15, 3 * n_queries))
    if n_queries == 1:
        axes = axes.reshape(1, -1)
    for row, (q_idx, neighbor_indices) in enumerate(zip(query_indices, neighbor_indices_list)):
        query_img, _ = dataset[q_idx]
        imgs = [query_img] + [dataset[idx.item()][0]
                              for idx in neighbor_indices[:k]]
        titles = ["Query"] + [f"N{i+1}" for i in range(k)]
        for col, (img, title) in enumerate(zip(imgs, titles)):
            img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) + \
                torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            axes[row, col].imshow(img.permute(1, 2, 0).clamp(0, 1))
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis('off')
    plt.tight_layout()
    plt.savefig("knn_grid.png", dpi=150)
    plt.show()


def get_knn_excluding_self(query_feat, gallery_feats, query_idx, k=5):
    query_feat = F.normalize(query_feat, p=2, dim=1)
    gallery_feats = F.normalize(gallery_feats, p=2, dim=1)
    similarities = torch.mm(query_feat, gallery_feats.t())
    _, indices = torch.topk(similarities, k=k + 1, dim=1)
    filtered = [idx for idx in indices[0] if idx != query_idx][:k]
    return torch.tensor(filtered)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 64
DATA_DIR = '../dataset/animal-10/'
CHECKPOINT_PATH = "./Models/SUP_best_rotational_IMAGENET-64-FULL.pth"
NUM_CLASSES = 10
finetuned = True

if finetuned:
    model = get_linear_model("./Models/best_rotational_IMAGENET-64-FULL.pth",
                             NUM_CLASSES, type='rotational', freeze=False)
    state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
    new_state_dict = {k.replace("module.", ""): v for k,
                      v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=True)
else:
    CHECKPOINT_PATH = "./Models/best_rotational_IMAGENET-64-FULL.pth"
    model = RotationalCNN()
    state_dict = torch.load(CHECKPOINT_PATH)
    model.load_state_dict(state_dict)

model = model.to(device)
model.eval()
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                         )])

_, val_dataset = load_dataset(IMG_SIZE, DATA_DIR, 'custom')
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
features_list, labels_list = [], []


def hook_fn(module, input, output): features_list.append(
    torch.flatten(output, 1).detach().cpu())


handle = model.backbone[4].register_forward_hook(hook_fn)
with torch.no_grad():
    for images, labels in val_loader:
        model(images.to(device))
        labels_list.append(labels)
        if len(features_list) * 64 >= 3000:
            break
handle.remove()

gallery_feats = torch.cat(features_list)[:3000].to(device)
gallery_labels = torch.cat(labels_list)[:3000]

k, n_queries = 5, 5
query_indices = np.random.choice(len(gallery_feats), n_queries, replace=False)
neighbor_indices_list = []

for q_idx in query_indices:
    q_feat = gallery_feats[q_idx].unsqueeze(0)
    neighbors = get_knn_excluding_self(q_feat, gallery_feats, q_idx, k=k)
    neighbor_indices_list.append(neighbors)
plot_grid_queries(query_indices, neighbor_indices_list, k, val_dataset)
