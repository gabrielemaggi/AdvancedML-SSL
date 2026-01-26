# ddp_utils.py
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchinfo import summary as torch_summary


def setup_ddp():
    """Initialize DDP process group and set device."""
    dist.init_process_group("nccl")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    return rank


def cleanup_ddp():
    """Destroy DDP process group."""
    dist.destroy_process_group()


def prepare_dataset_splits(full_dataset, data_perc=1.0, train_ratio=0.8,
                           subset_seed=7, split_seed=42):
    """
    Subset and split dataset into train/val indices.
    Returns: (train_indices, val_indices)
    """
    # Subset the dataset if needed
    if data_perc < 1.0:
        gen = torch.Generator().manual_seed(subset_seed)
        _, subset = torch.utils.data.random_split(
            range(len(full_dataset)), [1 - data_perc, data_perc], generator=gen
        )
        full_dataset = Subset(full_dataset, subset.indices)

    # Split into train/val
    gen = torch.Generator().manual_seed(split_seed)
    train_idx, val_idx = torch.utils.data.random_split(
        range(len(full_dataset)), [train_ratio, 1 - train_ratio], generator=gen
    )

    return train_idx.indices, val_idx.indices, full_dataset


def create_ddp_loaders(dataset_wrapper_class, base_dataset, transform,
                       train_indices, val_indices, batch_size,
                       num_workers=8, pin_memory=True):
    """
    Create train/val loaders with DistributedSampler.
    Returns: (train_loader, val_loader, train_sampler)
    """
    train_ds = dataset_wrapper_class(
        Subset(base_dataset, train_indices), transform)
    val_ds = dataset_wrapper_class(
        Subset(base_dataset, val_indices), transform)

    train_sampler = DistributedSampler(train_ds, shuffle=True)
    val_sampler = DistributedSampler(val_ds, shuffle=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=train_sampler,
        num_workers=num_workers, pin_memory=pin_memory, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, sampler=val_sampler,
        num_workers=num_workers, pin_memory=pin_memory, persistent_workers=True
    )

    return train_loader, val_loader, train_sampler


def init_model_ddp(model_class, rank, input_shape=None, **model_kwargs):
    """
    Initialize model, wrap with DDP, optionally show summary on rank 0.
    Returns: DDP-wrapped model
    """
    model = model_class(**model_kwargs).to(rank)
    if rank == 0 and input_shape is not None:
        torch_summary(model, input_shape)
    return DDP(model, device_ids=[rank])


def sync_training_metrics(local_loss, local_correct, local_total, device):
    """
    Synchronize training metrics across ranks using all_reduce.
    Returns: (global_avg_loss, global_accuracy)
    """
    metrics = torch.tensor(
        [local_loss, local_correct, local_total], device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

    global_loss = metrics[0].item() / metrics[2].item()
    global_acc = metrics[1].item() / metrics[2].item()
    return global_loss, global_acc


def sync_scalar_metrics(local_loss, local_total, device):
    """
    Synchronize scalar metrics (for contrastive learning without accuracy).
    Returns: global_avg_loss
    """
    metrics = torch.tensor([local_loss, local_total], device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    return metrics[0].item() / metrics[1].item()


def early_stopping_check(rank, val_loss, best_val_loss, patience_counter,
                         patience, model, checkpoint_path):
    """
    Rank 0 decides early stopping + checkpointing, then broadcasts decision.
    Returns: (should_stop: bool, new_best_loss, new_patience_counter)
    """
    stop_signal = torch.tensor(0, device=rank)  # 0 = continue, 1 = stop
    new_best = best_val_loss
    new_patience = patience_counter

    if rank == 0:
        if val_loss < best_val_loss:
            new_best = val_loss
            new_patience = 0
            torch.save(model.module.state_dict(), checkpoint_path)
        else:
            new_patience += 1
            if new_patience >= patience:
                stop_signal += 1

    # Broadcast stop decision to all ranks
    dist.broadcast(stop_signal, src=0)
    should_stop = stop_signal.item() > 0

    return should_stop, new_best, new_patience
