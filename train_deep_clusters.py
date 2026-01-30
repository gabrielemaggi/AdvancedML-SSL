import os
import torch
import torch.distributed as dist
import torch.optim as optim
from torchvision import datasets
from tqdm import tqdm
from dataset import DeepClusteringDataset, get_transforms
from model import ClusteringCNN
from sklearn.cluster import KMeans
from torch.nn.parallel import DistributedDataParallel as DDP


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def gather_features(features, indices, rank, world_size):
    """Gather features and indices from all ranks to rank 0"""
    # Get sizes from all ranks
    local_size = torch.tensor([features.size(0)], device=rank)
    sizes = [torch.zeros(1, dtype=torch.long, device=rank)
             for _ in range(world_size)]
    dist.all_gather(sizes, local_size)
    sizes = [int(s.item()) for s in sizes]
    max_size = max(sizes)

    # Pad tensors for all_gather
    if features.size(0) < max_size:
        padding = torch.zeros(
            (max_size - features.size(0), features.size(1)),
            device=rank, dtype=features.dtype
        )
        features = torch.cat([features, padding], dim=0)
        indices = torch.cat([
            indices,
            torch.zeros(max_size - indices.size(0),
                        dtype=torch.long, device=rank)
        ], dim=0)

    # Gather padded tensors
    gathered_features = [torch.zeros(max_size, features.size(
        1), device=rank) for _ in range(world_size)]
    gathered_indices = [torch.zeros(
        max_size, dtype=torch.long, device=rank) for _ in range(world_size)]

    dist.all_gather(gathered_features, features)
    dist.all_gather(gathered_indices, indices)

    # Unpad and concatenate on rank 0
    if rank == 0:
        all_features = []
        all_indices = []
        for i in range(world_size):
            all_features.append(gathered_features[i][:sizes[i]].cpu())
            all_indices.append(gathered_indices[i][:sizes[i]].cpu())
        return torch.cat(all_features, dim=0).numpy(), torch.cat(all_indices, dim=0)

    return None, None


def train(rank, world_size):
    setup(rank, world_size)
    torch.cuda.set_device(rank)

    # ==================== CONFIG ====================
    DATA_DIR = '../dataset/imagenet-1k-0'
    BATCH_SIZE_PER_GPU = 128  # Reduced for stability (was 512)
    EPOCHS = 50
    LR = 1e-3
    DATA_PERC = 0.1
    IMG_SIZE = 96
    NUM_CLUSTERS = 100
    CHECKPOINT_DIR = "checkpoints_deepclustering"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    # ================================================

    # Data preparation
    transform = get_transforms(IMG_SIZE, IMG_SIZE)
    full_dataset = datasets.ImageFolder(DATA_DIR)

    # Create train/val splits (only use train for clustering)
    total_samples = int(len(full_dataset) * DATA_PERC)
    indices = torch.randperm(len(full_dataset))[:total_samples]
    split = int(0.9 * total_samples)
    train_idx = indices[:split]
    # Not used for clustering, but kept for structure
    val_idx = indices[split:]

    # Create datasets and loaders
    train_dataset = DeepClusteringDataset(
        full_dataset, transform, indices=train_idx)

    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE_PER_GPU,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True  # Critical for DDP stability
    )

    # Model setup
    model = ClusteringCNN(num_clusters=NUM_CLUSTERS).to(rank)
    model = DDP(model, device_ids=[rank], find_unused_parameters=False)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = torch.nn.CrossEntropyLoss()

    # Pseudo-label buffer (only training indices will be populated)
    pseudo_labels = torch.zeros(len(full_dataset), dtype=torch.long).to(rank)
    for epoch in range(EPOCHS):
        train_sampler.set_epoch(epoch)

        # ===== STEP 1: Feature extraction =====
        model.eval()
        local_features = []
        local_indices = []

        with torch.no_grad():
            for (views, global_indices) in tqdm(train_loader,
                                                desc=f"Rank {rank} - Feat Extract",
                                                disable=(rank != 0)):
                # Use first view for feature extraction
                x = views[0].to(rank, non_blocking=True)
                features = model.module(x, return_features=True)  # [B, 128]
                local_features.append(features)
                local_indices.append(
                    global_indices.to(rank, non_blocking=True))

        # Concatenate local features
        local_features = torch.cat(local_features, dim=0)  # [N_local, 128]
        local_indices = torch.cat(local_indices, dim=0)    # [N_local]

        # ===== STEP 2: Gather features to rank 0 for clustering =====
        all_features, all_indices = gather_features(
            local_features, local_indices, rank, world_size
        )

        # ===== STEP 3: K-Means clustering (rank 0 only) =====
        if rank == 0:
            print(
                f"\nClustering {len(all_features)} features into {NUM_CLUSTERS} clusters...")
            kmeans = KMeans(n_clusters=NUM_CLUSTERS, n_init=20,
                            random_state=42, max_iter=300)
            cluster_labels = kmeans.fit_predict(all_features)
            cluster_labels = torch.from_numpy(cluster_labels).long().to(rank)

            # Create new pseudo-label buffer
            new_pseudo_labels = torch.zeros(
                len(full_dataset), dtype=torch.long).to(rank)
            # Assign labels ONLY to training samples using global indices
            for idx, global_idx in zip(cluster_labels, all_indices):
                new_pseudo_labels[global_idx] = idx

            pseudo_labels.copy_(new_pseudo_labels)
            print(f"Cluster distribution: {torch.bincount(cluster_labels)}")

        # Broadcast updated pseudo-labels to all ranks
        dist.broadcast(pseudo_labels, src=0)

        # ===== STEP 4: Training with pseudo-labels =====
        model.train()
        epoch_loss = 0.0
        total_samples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]",
                    disable=(rank != 0))
        for (views, global_indices) in pbar:
            img1 = views[0].to(rank, non_blocking=True)
            img2 = views[1].to(rank, non_blocking=True)

            global_indices = global_indices.to(rank, non_blocking=True)
            labels = pseudo_labels[global_indices]  # [B]

            optimizer.zero_grad()

            # Forward pass for both views
            logits1 = model(img1)
            logits2 = model(img2)

            # Symmetric loss (both views should predict same cluster)
            loss = 0.5 * criterion(logits1, labels) + \
                0.5 * criterion(logits2, labels)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * img1.size(0)
            total_samples += img1.size(0)
            pbar.set_postfix(loss=loss.item())

        # Sync loss across ranks
        epoch_loss_tensor = torch.tensor(
            [epoch_loss, total_samples], device=rank)
        dist.all_reduce(epoch_loss_tensor, op=dist.ReduceOp.SUM)
        global_loss = epoch_loss_tensor[0].item() / epoch_loss_tensor[1].item()

        if rank == 0:
            print(
                f"\nEpoch {epoch+1}/{EPOCHS} - Avg Loss: {global_loss:.4f}\n")

            # Save checkpoint
            checkpoint_path = os.path.join(
                CHECKPOINT_DIR,
                f"deepclustering_epoch_{epoch+1:03d}_loss_{global_loss:.4f}.pth"
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'pseudo_labels': pseudo_labels.cpu(),
                'cluster_centers': kmeans.cluster_centers_ if rank == 0 else None,
                'loss': global_loss,
            }, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}\n")

    cleanup()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=2, help="Number of GPUs")
    args = parser.parse_args()

    world_size = args.gpus
    torch.multiprocessing.spawn(
        train,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )
