import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchinfo import summary
from torchvision import datasets, models, transforms
from tqdm import tqdm  # For progress bars

# 1. Configuration
DATA_DIR = './dataset/imagenet-1k-0'
IMG_HEIGHT, IMG_WIDTH = 224, 224
NUM_CLASSES = 500
BATCH_SIZE = 512  # Total batch size
EPOCHS = 10
LEARNING_RATE = 1e-3
PATIENCE = 5  # Early stopping patience

# 2. Device Setup (Equivalent to MirroredStrategy)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_gpus = torch.cuda.device_count()
print(f"Using device: {device}")
print(f"Number of GPUs: {num_gpus}")

# 3. Data Transforms (Augmentation & Preprocessing)
# Keras: x / 255.0 happens automatically in ToTensor()
# Keras RandomRotation(0.1) is approx +/- 36 degrees
# Keras RandomZoom(0.1) is approx scale (0.9, 1.1)

train_transforms = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(degrees=36),
    transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)), # Equivalent to RandomZoom
    transforms.ToTensor(),
    # Standard normalization helps convergence
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 4. Load Data
#train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transforms)
#val_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), transform=val_transforms)
#
## Num_workers speeds up data loading (similar to AUTOTUNE)
#train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
#val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# 1. Load the dataset TWICE
# We do this so the training set gets augmentation, but the validation set stays clean.
full_train_data = datasets.ImageFolder(DATA_DIR)

dataset_size = len(full_train_data)
val_split = 0.2  # 20% for validation
val_size = int(dataset_size * val_split)
train_size = dataset_size - val_size

# Use a fixed generator for reproducibility (optional but recommended)
generator = torch.Generator().manual_seed(42)
train_indices, val_indices = torch.utils.data.random_split(
    range(dataset_size),
    [train_size, val_size],
    generator=generator
)

# 3. Create Subsets
# We pull the train indices from the "augmented" dataset
# And the val indices from the "clean" dataset
train_dataset = Subset(full_train_data, train_indices.indices)
val_dataset   = Subset(full_train_data, val_indices.indices)

# Contrastive training:
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ContrastiveDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, _ = self.base_dataset[idx]
        img1 = self.transform(img)
        img2 = self.transform(img)
        return img1, img2  # Two views

contrastive_dataset = ContrastiveDataset(train_dataset, train_transform)
contrastive_dataset_val = ContrastiveDataset(val_dataset, val_transforms)
# ---------------------------------

# 4. Create Loaders
train_loader = DataLoader(
    contrastive_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,          # Shuffle training data
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2
)

val_loader = DataLoader(
    contrastive_dataset_val,
    batch_size=BATCH_SIZE,
    shuffle=False,         # No need to shuffle validation
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2
)

print(f"Total Images: {dataset_size}")
print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")


# 5. Model Definition: ShuffleNet V2
def create_shufflenet_v2(num_classes):
    # Load ShuffleNet V2 (x1.0 variant is standard)
    # weights=None initializes random weights (scratch training)
    model = models.shufflenet_v2_x1_0(weights=None)

    # Replace the final Fully Connected layer (fc) to match our number of classes
    # ShuffleNet V2 x1.0 output channels is 1024
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model
# 5. Model Definition: ResNet-18
def create_resnet18(num_classes):
    # Load ResNet-18
    # weights=None initializes random weights (training from scratch)
    # Use weights='IMAGENET1K_V1' if you want pretrained weights
    model = models.resnet18(weights=None)

    # Replace the final Fully Connected layer (fc)
    # ResNet-18's final layer is named 'fc' and has 512 input features
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model

# 5. Model Definition: ResNet-18
def create_AlexNet(num_classes):
    # Load AlexNet
    model = models.alexnet(weights=None)

    # 1. Get the input features of the last layer
    in_features = model.classifier[1].in_features
    print(in_features)
    # 2. Replace the last layer with a new one for your specific number of classes
    # model.classifier[6] = nn.Linear(in_features, num_classes)

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, 4096),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(4096, 4096),
        nn.ReLU(inplace=True),
        nn.Linear(4096, num_classes)
    )

    return model

def create_AlexNet_for_contrastive(num_proj_hidden=2048, out_dim=128):
    # Load AlexNet without pretrained weights
    backbone = models.alexnet(weights=None)

    # Extract feature dimensions before the classifier
    # Original AlexNet flattens features to 9216 before classifier
    feature_dim = 9216  # You can also compute it dynamically if needed

    # Remove the original classifier
    backbone.classifier = nn.Identity()  # Now backbone outputs features of dim 9216

    # Define projection head: 2-layer MLP (common in SimCLR)
    projector = nn.Sequential(
        nn.Linear(feature_dim, num_proj_hidden),
        nn.BatchNorm1d(num_proj_hidden),
        nn.ReLU(inplace=True),
        nn.Linear(num_proj_hidden, out_dim),
        # Note: No normalization here; often done outside (e.g., L2 normalize embeddings)
    )

    # Combine backbone and projector
    class ContrastiveAlexNet(nn.Module):
        def __init__(self, backbone, projector):
            super().__init__()
            self.backbone = backbone
            self.projector = projector

        def forward(self, x):
            h = self.backbone(x)  # h: [B, 9216]
            z = self.projector(h)  # z: [B, out_dim]
            return z

    model = ContrastiveAlexNet(backbone, projector)
    return model


model = create_AlexNet_for_contrastive(2048, 128)

class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5, device='cuda'):
        super().__init__()
        self.temperature = temperature
        self.device = device

    def forward(self, z1, z2):
        """
        z1, z2: [B, D] — embeddings from two augmented views
        Returns scalar loss
        """
        B, D = z1.shape

        # Normalize embeddings (l2 norm)
        z1 = nn.functional.normalize(z1, dim=1)
        z2 = nn.functional.normalize(z2, dim=1)

        # Concatenate all embeddings: [2B, D]
        z = torch.cat([z1, z2], dim=0)  # [2B, D]

        # Compute similarity matrix: [2B, 2B]
        sim = torch.mm(z, z.T) / self.temperature  # cosine similarity scaled by temp

        # Mask out self-similarity (diagonal)
        mask = torch.eye(2 * B, dtype=torch.bool).to(self.device)
        sim.masked_fill_(mask, -float('inf'))

        # Positive pairs: (i, i+B) and (i+B, i)
        pos_pairs = torch.cat([torch.arange(B), torch.arange(B)], dim=0)
        targets = torch.cat([torch.arange(B, 2*B), torch.arange(0, B)], dim=0).to(self.device)

        # Compute cross-entropy loss
        loss = nn.CrossEntropyLoss()(sim, targets)
        return loss

print(model)
# Wrap in DataParallel for Multi-GPU training

model_stats = summary(model, input_size=(1, 3, 224, 224), verbose=0)
print(model_stats)

print(f"Total Parameters: {model_stats.total_params}")
print(f"Trainable Parameters: {model_stats.trainable_params}")

if num_gpus > 1:
    model = nn.DataParallel(model)
model = model.to(device)

# 6. Loss and Optimizer
# criterion = nn.CrossEntropyLoss()
criterion = NTXentLoss(temperature=0.5, device=device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 7. Helper Function for Accuracy
def calculate_accuracy(output, target, topk=(1, 5)):
    """Computes the accuracy over the k top predictions"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


# 8. Training Loop (Updated for Contrastive Learning)
best_val_loss = float('inf')
patience_counter = 0

print(f"Starting contrastive training on {num_gpus} GPUs...")
for epoch in range(EPOCHS):
    # --- TRAIN ---
    model.train()
    train_loss = 0.0
    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)

    for img1, img2 in loop:  # Each is [B, 3, 224, 224]

        optimizer.zero_grad()
        img1 = img1.to(device, non_blocking=True)
        img2 = img2.to(device, non_blocking=True)


        images = torch.cat([img1, img2], dim=0) # Shape: [2*B, 3, 224, 224]
        z = model(images) # Shape: [2*B, out_dim]
        z1, z2 = torch.split(z, img1.size(0), dim=0)


        # Compute contrastive loss
        loss = criterion(z1, z2)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    avg_train_loss = train_loss / len(train_loader)

    # --- VALIDATION ---
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for img1, img2 in val_loader:
            img1 = img1.to(device)
            img2 = img2.to(device)

            images = torch.cat([img1, img2], dim=0) # Shape: [2*B, 3, 224, 224]
            z = model(images) # Shape: [2*B, out_dim]
            z1, z2 = torch.split(z, img1.size(0), dim=0)

            loss = criterion(z1, z2)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Train Loss: {avg_train_loss:.6f} | "
          f"Val Loss: {avg_val_loss:.6f}")

    # --- Early Stopping & Checkpointing ---
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "best_contrastive_model.pth")
        print(f"  -> Validation loss improved. Model saved.")
    else:
        patience_counter += 1
        print(f"  -> No improvement. Patience {patience_counter}/{PATIENCE}")

    if patience_counter >= PATIENCE:
        print("Early stopping triggered.")
        break

# Save final model
torch.save(model.state_dict(), "final_contrastive_model.pth")
print("Training completed. Final model saved.")



# 8. Training Loop
best_val_loss = float('inf')
patience_counter = 0

print(f"Starting training on {num_gpus} GPUs...")
for epoch in range(EPOCHS):
    # --- TRAIN ---
    model.train()
    train_loss = 0.0
    train_top1 = 0.0

    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)

    for inputs, labels in loop:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        acc1, _ = calculate_accuracy(outputs, labels, topk=(1, 5))
        train_top1 += acc1.item()

        loop.set_postfix(loss=loss.item())

    avg_train_loss = train_loss / len(train_loader)
    avg_train_acc = train_top1 / len(train_loader)

    # --- VALIDATION ---
    model.eval()
    val_loss = 0.0
    val_top1 = 0.0
    val_top5 = 0.0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            acc1, acc5 = calculate_accuracy(outputs, labels, topk=(1, 5))
            val_top1 += acc1.item()
            val_top5 += acc5.item()

    avg_val_loss = val_loss / len(val_loader)
    avg_val_acc = val_top1 / len(val_loader)
    avg_val_top5 = val_top5 / len(val_loader)

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Train Loss: {avg_train_loss:.4f} Acc: {avg_train_acc:.2f}% | "
          f"Val Loss: {avg_val_loss:.4f} Acc: {avg_val_acc:.2f}% Top5: {avg_val_top5:.2f}%")

    # --- CALLBACKS (Early Stopping & Checkpoint) ---
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        # Save Best Model
        torch.save(model.state_dict(), "best_animal_model.pth")
        print(f"  -> Validation loss improved. Model saved.")
    else:
        patience_counter += 1
        print(f"  -> No improvement. Patience {patience_counter}/{PATIENCE}")

    if patience_counter >= PATIENCE:
        print("Early stopping triggered.")
        break

# Save final model
print("Saving final model...")
torch.save(model.state_dict(), "animal_classifier_920.pth")
