import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms
import torchvision.transforms.functional as TF
import random
import numpy as np
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, DistributedSampler, Subset

class ContrastiveDataset(Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, _ = self.base_dataset[idx]
        # Positive pair creation:
        return self.transform(img), self.transform(img)

class RotationDataset(Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, _ = self.base_dataset[idx] # Ignore original label

        if self.transform:
            img = self.transform(img)

        # Define the possible rotations
        # 0: 0°, 1: 90°, 2: 180°, 3: 270° (-90°)
        angles = [0, 90, 180, 270]
        label = random.randint(0, 3)
        angle = angles[label]

        if angle != 0:
            img = TF.rotate(img, angle)

        return img, label

class DownstreamDataset(Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, label = self.base_dataset[idx] # Ignore original label

        if self.transform:
            img = self.transform(img)

        return img, label

def get_transforms(IMG_HEIGHT, IMG_WIDTH):
    return transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.RandomResizedCrop(IMG_WIDTH, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_val_transforms(IMG_HEIGHT, IMG_WIDTH):
    return transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def load_dataset(IMG_SIZE, DATA_DIR=None, dataset='cifrar-10'):
    # --- 1. Define Transforms ---
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Validation: Only the essentials (Resize, ToTensor, Normalize)
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if dataset == 'cifrar-10':
        full_data = datasets.CIFAR10(root="../dataset/", train=True, download=True)
        # val_data_full   = datasets.CIFAR10(root="../dataset/", train=True, download=True, transform=val_transform)
    elif dataset == 'custom':
        full_data = datasets.ImageFolder(DATA_DIR)


    gen = torch.Generator().manual_seed(42) # Random seed
    train_idx, val_idx = torch.utils.data.random_split(range(len(full_data)), [0.8, 0.2], generator=gen) # split 80-20

    train_dataset = DownstreamDataset(Subset(full_data, train_idx.indices), train_transform)
    val_dataset = DownstreamDataset(Subset(full_data, val_idx.indices), val_transform)

    return train_dataset, val_dataset
