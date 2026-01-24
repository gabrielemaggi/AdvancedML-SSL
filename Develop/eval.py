import torch
import torch.nn as nn
from model import ContrastiveAlexNet
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Setup Model Architecture (must match the linear probe structure)
    num_classes = 924
    model = ContrastiveAlexNet()
    input_dim = model.projector[0].in_features
    model.projector = nn.Linear(input_dim, num_classes)

    # 2. Load trained linear weights
    model.load_state_dict(torch.load("linear_probe_model.pth", map_location=device))
    model.to(device)
    model.eval()

    # 3. Data Loading
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_ds = datasets.ImageFolder('../dataset/animal-ds/val/', transform=transform)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    # 4. Accuracy Calculation
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Accuracy on test set: {100 * correct / total:.2f}%')

if __name__ == "__main__":
    evaluate()
