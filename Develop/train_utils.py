import torch


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", disable=(rank != 0))

    total_loss = 0.0
    for img1, img2 in pbar:
        img1, img2 = img1.to(device, non_blocking=True), img2.to(
            device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        images = torch.cat([img1, img2], dim=0)
        z = model(images)
        z1, z2 = torch.split(z, img1.size(0), dim=0)
        loss = criterion(z1, z2)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad(), torch.cuda.amp.autocast():
        for img1, img2 in dataloader:
            img1, img2 = img1.to(device, non_blocking=True), img2.to(
                device, non_blocking=True)
            images = torch.cat([img1, img2], dim=0)
            z = model(images)
            z1, z2 = torch.split(z, img1.size(0), dim=0)
            loss = criterion(z1, z2)
            total_loss += loss.item()
    return total_loss / len(dataloader)
