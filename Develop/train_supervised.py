import csv
import os

import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from model import *  # Assuming your original model class
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm  # For progress bars
from torchinfo import summary
from dataset import *


def setup():
    torch.distributed.init_process_group("nccl")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    return rank


def evaluate(model, loader, criterion, rank, num_classes):
    model.eval()
    metrics = torch.tensor([0.0, 0.0, 0.0]).to(rank)  # [loss, correct, total]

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
    DATA_DIR = '../dataset/animal-10/'  # '../dataset/imagenet-1k-0/'
    BATCH_SIZE = 256
    NUM_CLASSES = 10
    LR = 1e-3
    EPOCHS = 20
    data_perc = 1.0
    IMG_SIZE = 64
    PATIENCE = 5

    CHECKPOINT_PATH = "best_rotational_IMAGENET-64-FULL.pth"

    train_dataset, val_dataset = load_dataset(IMG_SIZE, DATA_DIR, 'custom')

    # Split the dataset
    if data_perc < 1.0:
        gen = torch.Generator().manual_seed(7)  # Random seed
        _, down_stream = torch.utils.data.random_split(range(len(train_dataset)), [
                                                       1 - data_perc, data_perc], generator=gen)  # split 80-20
        train_dataset = Subset(train_dataset, down_stream.indices)
    else:
        train_dataset = train_dataset

    print(len(train_dataset))
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)

    # 4. Create Loaders
    train_loader = DataLoader(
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

    # model = create_AlexNet(NUM_CLASSES, pretrained=True)
    model = get_linear_model(f"./Models/{CHECKPOINT_PATH}", NUM_CLASSES,
                             type='rotational', freeze=False)

    # model = TinyAlexNet()
    # model = TinyCNN(NUM_CLASSES)

    if rank == 0:
        summary(model, (1, 3, 64, 64))
    model = model.to(rank)
    # model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    # model = create_AlexNet(500).to(rank)
    model = DDP(model, device_ids=[rank])

    criterion = nn.CrossEntropyLoss()
    # optimizer = optim.Adam(model.module.projector.parameters(), lr=LR)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR)

    # Track metrics
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    best_val_loss = float('inf')
    patience_counter = 0

    model.train()
    for epoch in range(EPOCHS):
        loop = tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)

        local_train_loss = 0.0
        local_correct = 0
        local_total = 0

        train_sampler.set_epoch(epoch)
        for imgs, labels in loop:
            imgs, labels = imgs.to(rank), labels.to(rank)

            labels_on_hot = F.one_hot(labels, num_classes=NUM_CLASSES).float()

            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs)
            loss = criterion(outputs, labels_on_hot)
            loss.backward()
            optimizer.step()

            local_train_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            local_correct += (preds == labels).sum().item()
            local_total += labels.size(0)

        # --- Synchronize Training Metrics ---
        metrics = torch.tensor(
            [local_train_loss, local_correct, local_total], device=rank)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

        global_loss = metrics[0].item() / metrics[2].item()
        global_acc = metrics[1].item() / metrics[2].item()

        # --- Validation Loop ---
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, rank, NUM_CLASSES)

        # --- Early Stopping Logic (Rank 0 controls, then broadcasts) ---
        stop_signal = torch.tensor(0, device=rank)  # 0 = continue, 1 = stop

        if rank == 0:
            print(
                f"Epoch {epoch+1}: Train Loss: {global_loss:.4f} | Acc: {global_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.module.state_dict(),
                           f"./Models/SUP_{CHECKPOINT_PATH}")
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    stop_signal += 1

            train_losses.append(global_loss)
            train_accs.append(global_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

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
        checkpoint_name = CHECKPOINT_PATH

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
