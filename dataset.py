import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets
from torchvision.transforms import v2
import random
import numpy as np
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import transforms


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


class DeepClusteringDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform, indices=None):
        self.dataset = dataset
        self.transform = transform
        self.indices = indices if indices is not None else list(
            range(len(dataset)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        global_idx = self.indices[idx]
        img, _ = self.dataset[global_idx]
        view1 = self.transform(img)
        view2 = self.transform(img)
        return (view1, view2), global_idx


class RotationDataset(Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, _ = self.base_dataset[idx]  # Ignore original label

        if self.transform:
            img = self.transform(img)

        # Define the possible rotations
        # 0: 0°, 1: 90°, 2: 180°, 3: 270° (-90°)
        angles = [0, 90, 180, 270]
        label = random.randint(0, 3)
        angle = angles[label]

        if angle != 0:
            img = v2.functional.rotate(img, angle)

        return img, label


class DownstreamDataset(Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, label = self.base_dataset[idx]

        if self.transform:
            img = self.transform(img)

        return img, label


def get_transforms(IMG_HEIGHT, IMG_WIDTH, rotation=None):
    # Rotation param deprecated

    blur_kernel_size = int(IMG_HEIGHT * 0.1)
    if blur_kernel_size % 2 == 0:
        blur_kernel_size += 1

    trasform = v2.Compose([
        v2.RandomResizedCrop(size=(IMG_HEIGHT, IMG_WIDTH),
                             scale=(0.08, 1.0), antialias=True),
        v2.RandomHorizontalFlip(p=0.6),
        v2.RandomApply(
            transforms=[v2.ColorJitter(
                brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2)],
            p=0.8
        ),
        v2.RandomGrayscale(p=0.2),
        v2.RandomApply(
            transforms=[v2.GaussianBlur(
                kernel_size=blur_kernel_size, sigma=(0.1, 2.0))],
            p=0.3
        ),
        v2.RandomApply(
            transforms=[v2.RandomSolarize(threshold=0.5)],
            p=0.2
        ),
        v2.ToImage(),  # Convert to tensor image
        # Convert to float32 and scale to [0, 1]
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return trasform


def get_val_transforms(IMG_HEIGHT, IMG_WIDTH):
    return v2.Compose([
        v2.Resize(size=(IMG_HEIGHT, IMG_WIDTH), antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def load_dataset(IMG_SIZE, DATA_DIR=None, dataset='cifar-10', preprocess=None):

    train_transform = v2.Compose([
        v2.Resize(size=(IMG_SIZE, IMG_SIZE), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomApply(
            transforms=[v2.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)],
            p=0.8
        ),
        v2.RandomGrayscale(p=0.2),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = get_val_transforms(IMG_SIZE, IMG_SIZE)

    if preprocess == "resnet-18":
        train_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

        # Sovrascriviamo val_transform
        val_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    if dataset == 'cifar-10':  # Fixed typo from 'cifrar-10'
        full_data = datasets.CIFAR10(
            root="../dataset/", train=True, download=True)
    elif dataset == 'custom':
        full_data = datasets.ImageFolder(DATA_DIR)

    gen = torch.Generator().manual_seed(42)  # Random seed
    train_idx, val_idx = torch.utils.data.random_split(
        range(len(full_data)), [0.8, 0.2], generator=gen)  # split 80-20

    train_dataset = DownstreamDataset(
        Subset(full_data, train_idx.indices), train_transform)
    val_dataset = DownstreamDataset(
        Subset(full_data, val_idx.indices), val_transform)

    return train_dataset, val_dataset
