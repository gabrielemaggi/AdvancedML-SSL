import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from model import ContrastiveAlexNet  # Assuming your original model class
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm  # For progress bars


def setup():
    torch.distributed.init_process_group("nccl")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    return rank

def create_AlexNet(num_classes):
    # Load AlexNet with pretrained ImageNet weights
    model = models.alexnet(weights='IMAGENET1K_V1')

    # 1. Freeze all weights in the convolutional base (features)
    for param in model.features.parameters():
        param.requires_grad = False

    # 2. Define the input dimension from the features output
    # AlexNet's features output a 256x6x6 tensor, which flattens to 9216
    in_features = 9216

    # 3. Replace the classifier
    # These layers will have requires_grad=True by default
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        #nn.Linear(in_features, 4096),
        #nn.ReLU(inplace=True),
        #nn.Dropout(p=0.5),
        #nn.Linear(4096, 4096),
        #nn.ReLU(inplace=True),
        nn.Linear(in_features, num_classes)
    )

    return model


def get_linear_model(checkpoint_path, num_classes):
    base_model = ContrastiveAlexNet()

    # 2. Load weights (handling the 'module.' prefix from DDP)
    state_dict = torch.load(checkpoint_path)
    base_model.load_state_dict(state_dict)

    # 3. Freeze backbone
    for param in base_model.parameters():
        param.requires_grad = False

    # 4. Replace Projector Head with Linear Layer
    input_dim = base_model.projector[0].in_features
    base_model.projector = nn.Sequential(
        nn.Linear(input_dim, num_classes),
    )
    return base_model

def evaluate(model, loader, criterion, rank):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 512
    with torch.no_grad():
        print(loader)
        for imgs, labels in loader:
            imgs, labels = imgs.to(rank), labels.to(rank)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


def main():
    rank = setup()

    # Config
    DATA_DIR = '../dataset/imagenet-1k-0/'
    BATCH_SIZE = 512
    NUM_CLASSES = 500
    LR = 1e-3
    EPOCHS = 5

    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_train_data = datasets.ImageFolder(DATA_DIR, transform=transform)

    dataset_size = len(full_train_data)
    val_split = 0.2  # 20% for validation
    val_size = int(dataset_size * val_split)
    train_size = dataset_size - val_size

    generator = torch.Generator().manual_seed(42)
    train_indices, val_indices = torch.utils.data.random_split(
        range(dataset_size),
        [train_size, val_size],
        generator=generator
    )

    train_dataset = Subset(full_train_data, train_indices.indices)
    val_dataset   = Subset(full_train_data, val_indices.indices)

    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)

    # 4. Create Loaders
    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        sampler=train_sampler
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        sampler=val_sampler
    )

    # val_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), transform=transform)
    # val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)


    model = get_linear_model("best_contrastive_model_2_Lr.pth", NUM_CLASSES).to(rank)
    #  model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    # model = create_AlexNet(500).to(rank)
    model = DDP(model, device_ids=[rank])

    criterion = nn.CrossEntropyLoss()
    # optimizer = optim.Adam(model.module.projector.parameters(), lr=LR)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)


    # Track metrics
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []


    model.train()
    for epoch in range(EPOCHS):
        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)

        total_train_loss = 0.0
        correct_train = 0
        total_train = 0

        train_sampler.set_epoch(epoch)
        for imgs, labels in loop:
            imgs, labels = imgs.to(rank), labels.to(rank)

            labels_on_hot = F.one_hot(labels, num_classes=NUM_CLASSES).float()

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels_on_hot)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)

            correct_train += (preds == labels).sum().item()
            # if rank == 0:
                # print((preds == labels).sum().item())
            total_train += labels.size(0)

        avg_train_loss = total_train_loss / total_train
        train_acc = correct_train / total_train

        # --- Validation Loop (all ranks compute, but sync not needed for metric reporting) ---
        # val_loss, val_acc = evaluate(model, val_loader, criterion, rank)

        # Gather metrics from all ranks? For simplicity, we just use local rank's val (approximate)
        # In strict settings, you'd all-reduce, but for linear probing it's often fine.

        if rank == 0:
            train_losses.append(avg_train_loss)
            train_accs.append(train_acc)
        #    val_losses.append(val_loss)
        #    val_accs.append(val_acc)

            print(f"Epoch {epoch+1}/{EPOCHS} | "
                f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.4f} | ")
        #            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        #    # Save best model based on val acc
        #    if epoch == 0 or val_acc > max(val_accs[:-1]):
        #        torch.save(model.module.state_dict(), "linear_probe_model_best.pth")
    # PLOTTING
    # --- Plotting (only rank 0) ---
    if rank == 0:
        epochs_range = range(1, EPOCHS + 1)

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, train_losses, label='Train Loss')
        # plt.plot(epochs_range, val_losses, label='Val Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, train_accs, label='Train Acc')
        # plt.plot(epochs_range, val_accs, label='Val Acc')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.legend()

        plt.tight_layout()
        plt.savefig("linear_probe_metrics.png")
        plt.show()
    torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main()
