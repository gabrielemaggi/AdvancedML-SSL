import torch
import torch.nn as nn
from torchvision import models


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
