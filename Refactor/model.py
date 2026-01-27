import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F


class ContrastiveCNN(nn.Module):
    def __init__(self, num_proj_hidden=64, out_dim=32):
        super().__init__()

        self.backbone = TinyCNN().features
        self.projector = nn.Sequential(
            nn.Linear(128, num_proj_hidden),
            nn.BatchNorm1d(num_proj_hidden),
            nn.ReLU(),
            nn.Linear(num_proj_hidden, out_dim),
        )

    def forward(self, x):
        h = self.backbone(x)
        h = torch.flatten(h, 1)
        return self.projector(h)


class RotationalCNN(nn.Module):
    def __init__(self, num_proj_hidden=64, out_dim=4):
        super().__init__()

        self.backbone = TinyCNN().features
        self.projector = nn.Sequential(
            nn.Linear(128, num_proj_hidden),
            nn.BatchNorm1d(num_proj_hidden),
            nn.ReLU(),
            nn.Linear(num_proj_hidden, out_dim),
        )

    def forward(self, x):
        h = self.backbone(x)
        h = torch.flatten(h, 1)
        return self.projector(h)


class Conv_Block(nn.Module):
    def __init__(self, input, convsize, output, kernel=3, padding=1, stride=1):
        super(Conv_Block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input, convsize, kernel_size=kernel,
                      stride=stride, padding=padding),
            nn.BatchNorm2d(convsize),
            nn.ReLU(inplace=False),
            nn.Conv2d(convsize, output, kernel_size=kernel,
                      stride=1, padding=padding),
            nn.BatchNorm2d(output),
            nn.ReLU(inplace=False),
        )
        if input != output or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(input, output, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(output)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        id = x
        out = self.conv(x)
        out = out + self.shortcut(id)
        return out


class TinyCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(TinyCNN, self).__init__()

        self.features = nn.Sequential(
            Conv_Block(3, 32, 32, stride=1),
            Conv_Block(32, 64, 64, stride=2),
            Conv_Block(64, 64, 64, stride=2),
            Conv_Block(64, 128, 128, stride=2),
            Conv_Block(128, 128, 128, stride=2),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# =============================================================================
# UNIVERSAL MODEL LOADER
# =============================================================================

def load_model(
    model_type,
    checkpoint_path=None,
    num_classes=10,
    freeze_backbone=False,
    use_dropout=True,
    device='cpu',
    verbose=True
):
    """
    Universal model loader that handles all model types.

    Args:
        model_type (str): Type of model to load. Options:
            - 'contrastive': ContrastiveCNN (self-supervised)
            - 'contrastive_linear': ContrastiveCNN with linear classifier
            - 'rotational': RotationalCNN (self-supervised)
            - 'rotational_linear': RotationalCNN with linear classifier
            - 'tinycnn': TinyCNN (supervised)
            - 'tinyalexnet': TinyAlexNet (supervised)
            - 'alexnet': Standard AlexNet
            - 'alexnet_pretrained': ImageNet pretrained AlexNet

        checkpoint_path (str, optional): Path to checkpoint file
        num_classes (int): Number of output classes (for classification)
        freeze_backbone (bool): Whether to freeze feature extractor
        use_dropout (bool): Whether to use dropout in linear head
        device (str): Device to load model on ('cpu', 'cuda', etc.)
        verbose (bool): Print loading information

    Returns:
        model: Loaded PyTorch model

    Examples:
        # Load pretrained contrastive model for linear evaluation
        model = load_model('contrastive_linear', 'checkpoint.pth', num_classes=10, freeze_backbone=True)

        # Load supervised TinyCNN
        model = load_model('tinycnn', 'best_model.pth', num_classes=100)

        # Load ImageNet pretrained AlexNet
        model = load_model('alexnet_pretrained', num_classes=10, freeze_backbone=True)
    """

    model = None

    # ===== Self-Supervised Models =====
    if model_type == 'contrastive':
        model = ContrastiveCNN()

    elif model_type == 'contrastive_linear':
        # Load pretrained contrastive model and add linear classifier
        base_model = ContrastiveCNN()
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location=device)
            base_model.load_state_dict(state_dict)

        if freeze_backbone:
            for param in base_model.parameters():
                param.requires_grad = False

        # Replace projector with linear classifier
        input_dim = base_model.projector[0].in_features
        if use_dropout:
            base_model.projector = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(input_dim, num_classes),
            )
        else:
            base_model.projector = nn.Linear(input_dim, num_classes)
        model = base_model

    elif model_type == 'rotational':
        model = RotationalCNN()

    elif model_type == 'rotational_linear':
        # Load pretrained rotational model and add linear classifier
        base_model = RotationalCNN()
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location=device)
            base_model.load_state_dict(state_dict)

        if freeze_backbone:
            for param in base_model.parameters():
                param.requires_grad = False

        # Replace projector with linear classifier
        input_dim = base_model.projector[0].in_features
        if use_dropout:
            base_model.projector = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(input_dim, num_classes),
            )
        else:
            base_model.projector = nn.Linear(input_dim, num_classes)
        model = base_model

    # ===== Supervised Models =====
    elif model_type == 'tinycnn':
        model = TinyCNN(num_classes=num_classes)

    elif model_type == 'alexnet':
        model = models.alexnet(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, 2048),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(2048, num_classes)
        )

    elif model_type == 'alexnet_pretrained':
        model = models.alexnet(weights='IMAGENET1K_V1')
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False

        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, 2048),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(2048, num_classes)
        )

    else:
        raise ValueError(f"Unknown model_type: {model_type}. Valid options: "
                         "'contrastive', 'contrastive_linear', 'rotational', "
                         "'rotational_linear', 'tinycnn', 'tinyalexnet', "
                         "'alexnet', 'alexnet_pretrained'")

    # Load checkpoint if provided (for models that haven't loaded it yet)
    if checkpoint_path and model_type not in ['contrastive_linear', 'rotational_linear']:
        try:
            state_dict = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(state_dict)
            if verbose:
                print(f"✓ Loaded checkpoint: {checkpoint_path}")
        except Exception as e:
            print(f"✗ Error loading checkpoint: {e}")

    model = model.to(device)
    model.eval()

    if verbose:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel()
                               for p in model.parameters() if p.requires_grad)
        print(f"Model: {model_type}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        if freeze_backbone:
            print(f"Backbone frozen: Yes")

    return model


def load_models_batch(model_configs, device='cpu', verbose=True):
    """
    Load multiple models at once.

    Args:
        model_configs (list): List of dicts with model configuration
            Each dict should have: 'model_type', 'checkpoint_path', and optional params
        device (str): Device to load models on
        verbose (bool): Print loading information

    Returns:
        dict: Dictionary mapping model names to loaded models

    Example:
        configs = [
            {
                'name': 'contrastive_imagenet',
                'model_type': 'contrastive_linear',
                'checkpoint_path': 'contrastive_imagenet.pth',
                'num_classes': 100,
                'freeze_backbone': True
            },
            {
                'name': 'supervised_cifar',
                'model_type': 'tinycnn',
                'checkpoint_path': 'tinycnn_cifar.pth',
                'num_classes': 10
            }
        ]
        models = load_models_batch(configs)
    """
    loaded_models = {}

    if verbose:
        print(f"\n{'='*60}")
        print(f"Loading {len(model_configs)} models...")
        print(f"{'='*60}\n")

    for i, config in enumerate(model_configs, 1):
        name = config.get('name', f'model_{i}')

        if verbose:
            print(f"[{i}/{len(model_configs)}] Loading: {name}")

        try:
            model = load_model(
                model_type=config['model_type'],
                checkpoint_path=config.get('checkpoint_path'),
                num_classes=config.get('num_classes', 10),
                freeze_backbone=config.get('freeze_backbone', False),
                use_dropout=config.get('use_dropout', True),
                device=device,
                verbose=verbose
            )
            loaded_models[name] = model
            if verbose:
                print(f"✓ Successfully loaded {name}\n")
        except Exception as e:
            print(f"✗ Error loading {name}: {e}\n")

    if verbose:
        print(f"{'='*60}")
        print(
            f"Successfully loaded {len(loaded_models)}/{len(model_configs)} models")
        print(f"{'='*60}\n")

    return loaded_models


def get_linear_model(checkpoint_path, num_classes, freeze=True, type='contrastive'):
    """Legacy function - use load_model() instead"""
    model_type = f'{type}_linear'
    return load_model(model_type, checkpoint_path, num_classes, freeze)


def get_pretrained_tinyalex_model(checkpoint_path, num_classes, freeze=False):
    """Legacy function - use load_model() instead"""
    return load_model('tinyalexnet', checkpoint_path, num_classes, freeze)


def create_AlexNet(num_classes, pretrained=False, freeze=True):
    """Legacy function - use load_model() instead"""
    model_type = 'alexnet_pretrained' if pretrained else 'alexnet'
    return load_model(model_type, None, num_classes, freeze)


def load_backbone_only(
    model_type,
    checkpoint_path,
    device='cpu',
    verbose=True
):
    """
    Load only the backbone (feature extractor) of a model, discarding the classifier.
    Useful for feature extraction, KNN, t-SNE visualization, etc.

    Args:
        model_type (str): Type of model ('contrastive', 'contrastive_linear',
                         'rotational', 'rotational_linear', 'tinycnn',
                         'tinyalexnet', 'alexnet', 'alexnet_pretrained')
        checkpoint_path (str): Path to checkpoint file
        device (str): Device to load on
        verbose (bool): Print information

    Returns:
        backbone: nn.Module containing only the feature extractor
        feature_dim: int, dimension of the output features

    Examples:
        # Load backbone from contrastive model
        backbone, feat_dim = load_backbone_only('contrastive', 'model.pth')

        # Load backbone from finetuned model
        backbone, feat_dim = load_backbone_only('contrastive_linear', 'finetuned.pth')

        # Use for feature extraction
        with torch.no_grad():
            features = backbone(images)
            features = torch.flatten(features, 1)  # [batch, feature_dim]
    """

    backbone = None
    feature_dim = None

    # Load the full model first
    if model_type in ['contrastive', 'contrastive_linear', 'contrastive_transfer']:
        # For contrastive models
        if model_type == 'contrastive':
            model = ContrastiveCNN()
            if checkpoint_path:
                state_dict = torch.load(checkpoint_path, map_location=device)
                new_state_dict = {
                    k.replace("module.", ""): v for k, v in state_dict.items()}
                model.load_state_dict(new_state_dict)
        else:
            # For finetuned models, we just need the backbone
            model = ContrastiveCNN()
            # Create a temporary linear head to match checkpoint structure
            input_dim = model.projector[0].in_features
            model.projector = nn.Sequential(
                nn.Dropout(0.5), nn.Linear(input_dim, 10))
            if checkpoint_path:
                state_dict = torch.load(checkpoint_path, map_location=device)
                new_state_dict = {
                    k.replace("module.", ""): v for k, v in state_dict.items()}
                # Only load backbone weights
                backbone_state = {
                    k: v for k, v in new_state_dict.items() if k.startswith('backbone')}
                model.load_state_dict(backbone_state, strict=False)

        backbone = model.backbone
        feature_dim = 128  # TinyCNN backbone output

    elif model_type in ['rotational', 'rotational_linear', 'rotational_transfer']:
        # For rotational models
        if model_type == 'rotational':
            model = RotationalCNN()
            if checkpoint_path:
                state_dict = torch.load(checkpoint_path, map_location=device)
                new_state_dict = {
                    k.replace("module.", ""): v for k, v in state_dict.items()}
                model.load_state_dict(new_state_dict)
        else:
            # For finetuned models
            model = RotationalCNN()
            input_dim = model.projector[0].in_features
            model.projector = nn.Sequential(
                nn.Dropout(0.5), nn.Linear(input_dim, 10))
            if checkpoint_path:
                state_dict = torch.load(checkpoint_path, map_location=device)
                new_state_dict = {
                    k.replace("module.", ""): v for k, v in state_dict.items()}
                # Only load backbone weights
                backbone_state = {
                    k: v for k, v in new_state_dict.items() if k.startswith('backbone')}
                model.load_state_dict(backbone_state, strict=False)

        backbone = model.backbone
        feature_dim = 128  # TinyCNN backbone output

    elif model_type == 'tinycnn':
        model = TinyCNN(num_classes=10)
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location=device)
            new_state_dict = {
                k.replace("module.", ""): v for k, v in state_dict.items()}
            # Only load features (backbone) weights
            features_state = {
                k: v for k, v in new_state_dict.items() if k.startswith('features')}
            model.load_state_dict(features_state, strict=False)

        backbone = model.features
        feature_dim = 128

    elif model_type in ['alexnet', 'alexnet_pretrained']:
        if model_type == 'alexnet_pretrained':
            model = models.alexnet(weights='IMAGENET1K_V1')
        else:
            model = models.alexnet(weights=None)
            if checkpoint_path:
                state_dict = torch.load(checkpoint_path, map_location=device)
                new_state_dict = {
                    k.replace("module.", ""): v for k, v in state_dict.items()}
                features_state = {
                    k: v for k, v in new_state_dict.items() if k.startswith('features')}
                model.load_state_dict(features_state, strict=False)

        backbone = model.features
        # AlexNet features output (for 224x224 input)
        feature_dim = 256 * 6 * 6

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    backbone = backbone.to(device)
    backbone.eval()

    # Freeze all parameters
    for param in backbone.parameters():
        param.requires_grad = False

    if verbose:
        total_params = sum(p.numel() for p in backbone.parameters())
        print(f"Backbone loaded: {model_type}")
        print(f"Feature dimension: {feature_dim}")
        print(f"Parameters: {total_params:,}")
        if checkpoint_path:
            print(f"Checkpoint: {checkpoint_path}")

    return backbone, feature_dim


def load_backbones_batch(model_configs, device='cpu', verbose=True):
    """
    Load multiple backbones at once for feature extraction.

    Args:
        model_configs: List of dicts with 'model_type', 'checkpoint_path', 'name' (optional)
        device: Device to load on
        verbose: Print information

    Returns:
        dict: Dictionary mapping model names to (backbone, feature_dim) tuples

    Example:
        configs = [
            {'name': 'contrastive', 'model_type': 'contrastive', 'checkpoint_path': 'model1.pth'},
            {'name': 'rotational', 'model_type': 'rotational', 'checkpoint_path': 'model2.pth'},
        ]
        backbones = load_backbones_batch(configs)

        # Use them
        features1 = backbones['contrastive'][0](images)
        features2 = backbones['rotational'][0](images)
    """
    loaded_backbones = {}

    if verbose:
        print(f"\n{'='*60}")
        print(f"Loading {len(model_configs)} backbones...")
        print(f"{'='*60}\n")

    for i, config in enumerate(model_configs, 1):
        name = config.get('name', f'backbone_{i}')

        if verbose:
            print(f"[{i}/{len(model_configs)}] Loading: {name}")

        try:
            backbone, feat_dim = load_backbone_only(
                model_type=config['model_type'],
                checkpoint_path=config.get('checkpoint_path'),
                device=device,
                verbose=verbose
            )
            loaded_backbones[name] = (backbone, feat_dim)
            if verbose:
                print(f"✓ Successfully loaded {name}\n")
        except Exception as e:
            print(f"✗ Error loading {name}: {e}\n")

    if verbose:
        print(f"{'='*60}")
        print(
            f"Successfully loaded {len(loaded_backbones)}/{len(model_configs)} backbones")
        print(f"{'='*60}\n")

    return loaded_backbones
