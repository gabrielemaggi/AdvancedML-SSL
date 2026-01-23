import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm


# --- 1. DDP SETUP ---
def setup():
    dist.init_process_group("nccl")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    return rank

def cleanup():
    dist.destroy_process_group()

# --- 2. MODEL DEFINITION ---
class ContrastiveAlexNet(nn.Module):
    def __init__(self, num_proj_hidden=2048, out_dim=128):
        super().__init__()
        self.backbone = models.alexnet(weights=None)
        for m in self.backbone.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False
        self.backbone.classifier = nn.Identity()

        self.projector = nn.Sequential(
            nn.Linear(9216, num_proj_hidden),
            nn.BatchNorm1d(num_proj_hidden),
            nn.ReLU(inplace=False),
            nn.Linear(num_proj_hidden, out_dim),
        )

    def forward(self, x):
        h = self.backbone(x)
        return self.projector(h)

# --- 3. LOSS FUNCTION ---
class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z1, z2):
        batch_size = z1.shape[0]
        z1 = nn.functional.normalize(z1, dim=1)
        z2 = nn.functional.normalize(z2, dim=1)

        representations = torch.cat([z1, z2], dim=0)
        sim_matrix = torch.mm(representations, representations.T) / self.temperature

        mask = torch.eye(2 * batch_size, device=z1.device).bool()
        sim_matrix = sim_matrix.masked_fill(mask, -float('inf'))

        targets = torch.arange(batch_size, device=z1.device)
        targets = torch.cat([targets + batch_size, targets], dim=0)

        return self.criterion(sim_matrix, targets)

# --- 4. DATASET ---
class ContrastiveDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform
    def __len__(self): return len(self.base_dataset)
    def __getitem__(self, idx):
        img, _ = self.base_dataset[idx]
        return self.transform(img), self.transform(img)

# --- 5. MAIN TRAINING ---
def main():
    rank = setup()

    # Config
    DATA_DIR = './dataset/imagenet-1k-0'
    BATCH_SIZE_PER_GPU = 512 # Adjust this based on your VRAM
    EPOCHS = 10
    PATIENCE = 5
    LR = 1e-3

    # Transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset & Sampler
    full_data = datasets.ImageFolder(DATA_DIR)
    # Subset logic (using your 80/20 split)
    gen = torch.Generator().manual_seed(42)
    train_idx, val_idx = torch.utils.data.random_split(range(len(full_data)), [0.8, 0.2], generator=gen)

    train_ds = ContrastiveDataset(Subset(full_data, train_idx.indices), train_transform)
    val_ds = ContrastiveDataset(Subset(full_data, val_idx.indices), train_transform)

    # DistributedSampler is REQUIREMENT for DDP
    train_sampler = DistributedSampler(train_ds, shuffle=True)
    val_sampler = DistributedSampler(val_ds, shuffle=False)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE_PER_GPU, sampler=train_sampler,
        num_workers=8, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE_PER_GPU, sampler=val_sampler,
        num_workers=8, pin_memory=True, persistent_workers=True
    )

    # Model & DDP Wrap
    model = ContrastiveAlexNet().to(rank)
    model = DDP(model, device_ids=[rank])

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = NTXentLoss(temperature=0.5)
    scaler = GradScaler('cuda') # AMP: Automatic Mixed Precision

    best_val_loss = float('inf')
    patience_counter = 0
    # Training loop:
    for epoch in range(EPOCHS):
        train_sampler.set_epoch(epoch)
        model.train()

        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", disable=(rank != 0))

        for img1, img2 in pbar:
            img1, img2 = img1.to(rank, non_blocking=True), img2.to(rank, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            images = torch.cat([img1, img2], dim=0) # Shape: [2*B, 3, 224, 224]

            z = model(images) # Shape: [2*B, out_dim]

            # Split them back for the loss function
            z1, z2 = torch.split(z, img1.size(0), dim=0)

            loss = criterion(z1, z2)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            if rank == 0: pbar.set_postfix(loss=loss.item())

        # Validation on pretex task:
        avg_train_loss = train_loss / len(train_loader)

        # --- VALIDATION ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for img1, img2 in val_loader:
                img1, img2 = img1.to(rank, non_blocking=True), img2.to(rank, non_blocking=True)

                images = torch.cat([img1, img2], dim=0) # Shape: [2*B, 3, 224, 224]
                z = model(images) # Shape: [2*B, out_dim]
                z1, z2 = torch.split(z, img1.size(0), dim=0)

                loss = criterion(z1, z2)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        if rank == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] "
                    f"Train Loss: {avg_train_loss:.6f} | "
                    f"Val Loss: {avg_val_loss:.6f}")

            # --- Early Stopping & Checkpointing ---
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), "best_contrastive_model.pth")
                print("  -> Validation loss improved. Model saved.")
            else:
                patience_counter += 1
                print(f"  -> No improvement. Patience {patience_counter}/{PATIENCE}")

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

            # Validation logic (Rank 0 only for logging)
            print(f"Epoch {epoch} finished. Avg Loss: {train_loss/len(train_loader):.4f}")
            torch.save(model.module.state_dict(), "best_ddp_model.pth")

    cleanup()

if __name__ == "__main__":
    main()
