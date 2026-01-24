import csv
import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from model import *  # Assuming your original model class
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm  # For progress bars


def setup():
    torch.distributed.init_process_group("nccl")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    return rank



def evaluate(model, loader, criterion, rank, num_classes):
    model.eval()
    metrics = torch.tensor([0.0, 0.0, 0.0]).to(rank) # [loss, correct, total]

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

    avg_loss = metrics[0].item() / metrics[2].item()
    acc = metrics[1].item() / metrics[2].item()
    return avg_loss, acc



def main():
    rank = setup()

    # Config
    DATA_DIR = '../dataset/imagenet-1k-0/'
    BATCH_SIZE = 256
    NUM_CLASSES = 10
    LR = 1e-3
    EPOCHS = 20
    data_perc = 1.00
    IMG_SIZE = 32

    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


    # full_train_data = datasets.ImageFolder(DATA_DIR, transform=transform)
    full_train_data = datasets.CIFAR10(root="../dataset/", train=True, download=True, transform=transform)


    dataset_size = len(full_train_data)
    generator = torch.Generator().manual_seed(42)
    train_indices, val_indices = torch.utils.data.random_split(
        range(dataset_size),
        [0.8, 0.2],
        generator=generator
    )

    train_dataset = Subset(full_train_data, train_indices.indices)
    val_dataset   = Subset(full_train_data, val_indices.indices)

    # Split the dataset
    if data_perc < 0.9:
        gen = torch.Generator().manual_seed(7) # Random seed
        _, down_stream = torch.utils.data.random_split(range(len(train_dataset)), [1-data_perc, data_perc], generator=gen) # split 80-20
        train_dataset = Subset(train_dataset, down_stream.indices)
    else:
        train_dataset = train_dataset



    print(len(val_dataset))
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


    # model = get_linear_model("best_contrastive_model_CIFRAR.pth", NUM_CLASSES)

    model = TinyAlexNet()
    model = model.to(rank)
    # model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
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
        val_loss, val_acc = evaluate(model, val_loader, criterion, rank, NUM_CLASSES)

        if rank == 0:
            train_losses.append(avg_train_loss)
            train_accs.append(train_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

            print(f"Epoch {epoch+1}/{EPOCHS} | "
                f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

            # Save best model based on val acc
            if epoch == 0 or val_acc > max(val_accs[:-1]):
                torch.save(model.module.state_dict(), f"finetuned_{data_perc}_model_best.pth")
    # PLOTTING
    # --- Plotting (only rank 0) ---
    if rank == 0:
        epochs_range = range(1, EPOCHS + 1)

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, train_losses, label='Train Loss')
        plt.plot(epochs_range, val_losses, label='Val Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, train_accs, label='Train Acc')
        plt.plot(epochs_range, val_accs, label='Val Acc')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.legend()

        plt.tight_layout()
        plt.savefig("linear_probe_metrics.png")
        plt.show()

    # LOG TO CSV
    def log_results_to_csv(filename, data_perc, checkpoint_path, final_acc):
        file_exists = os.path.isfile(filename)
        headers = ['data_perc', 'checkpoint_path', 'final_accuracy']
        with open(filename, mode='a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            if not file_exists:
                writer.writeheader()
            writer.writerow({
                'data_perc': data_perc,
                'checkpoint_path': checkpoint_path,
                'final_accuracy': f"{final_acc:.4f}"
            })

    if rank == 0:
        final_validation_accuracy = val_accs[-1]
        checkpoint_name = "best_contrastive_model_SUPERVISED.pth"

        log_results_to_csv(
            filename="experiment_results.csv",
            data_perc=data_perc,
            checkpoint_path=checkpoint_name,
            final_acc=final_validation_accuracy
        )

        print(f"Results logged to experiment_results.csv")

    torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main()
