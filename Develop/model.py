import torch
import torch.nn as nn
from torchvision import models


class ContrastiveAlexNet(nn.Module):
    def __init__(self, num_proj_hidden=2048, out_dim=128):
        super().__init__()

        self.backbone = TinyAlexNet().features # models.alexnet(weights=None)
        # self.backbone.classifier = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(4096, num_proj_hidden),
            nn.BatchNorm1d(num_proj_hidden),
            nn.ReLU(),
            nn.Linear(num_proj_hidden, out_dim),
        )

    def forward(self, x):
        h = self.backbone(x)
        h = torch.flatten(h, 1)
        return self.projector(h)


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
        nn.Dropout(0.5),
        nn.Linear(input_dim, num_classes),
    )
    return base_model

def get_pretrained_tinyalex_model(checkpoint_path, num_classes, freeze=False):
    base_model = TinyAlexNet()

    state_dict = torch.load(checkpoint_path)

    base_model.load_state_dict(state_dict)
    if freeze:
        for param in base_model.parameters():
            param.requires_grad = False

    return base_model


def create_AlexNet(num_classes):
    # Load AlexNet
    model = models.alexnet(weights=None)

    in_features = model.classifier[1].in_features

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

class TinyAlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super(TinyAlexNet, self).__init__()

        self.features = nn.Sequential(
            # Layer 1: Smaller kernel (3x3 or 5x5) for 32x32 input
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # Output: 16x16

            # Layer 2
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # Output: 8x8

            # Layer 3 & 4: Simplified stack
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # Output: 4x4
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, num_classes),
            #nn.Dropout(p=0.5),
            # Input features = 256 channels * 4 * 4 spatial size
            #nn.Linear(256 * 4 * 4, 1024),
            #nn.ReLU(inplace=True),
            #nn.Dropout(p=0.5),
            #nn.Linear(1024, 1024),
            #nn.ReLU(inplace=True),
            #nn.Linear(1024, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x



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
