import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from model import load_backbone_only
from dataset import load_dataset


def extract_features(backbone, dataloader, max_samples=3000, device='cpu'):
    """
    Extract features using a backbone model.

    Returns:
        features: numpy array of features
        labels: numpy array of labels
    """
    features_list, labels_list = [], []

    backbone.eval()
    with torch.no_grad():
        for images, labels in dataloader:
            feats = backbone(images.to(device))
            feats = torch.flatten(feats, 1).cpu().numpy()
            features_list.append(feats)
            labels_list.append(labels.numpy())

            current_total = np.concatenate(features_list).shape[0]
            if current_total >= max_samples:
                break

    X = np.concatenate(features_list)[:max_samples]
    y = np.concatenate(labels_list)[:max_samples]

    return X, y


def compute_tsne(features, n_components_pca=50, perplexity=40, random_state=42):
    """
    Apply PCA then t-SNE for dimensionality reduction.

    Args:
        features: numpy array of features
        n_components_pca: Number of PCA components
        perplexity: t-SNE perplexity parameter
        random_state: Random seed

    Returns:
        2D numpy array after t-SNE
    """
    print(f"  Applying PCA ({n_components_pca} components)...")
    X_pca = PCA(n_components=n_components_pca,
                random_state=random_state).fit_transform(features)

    print(f"  Applying t-SNE (perplexity={perplexity})...")
    X_tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init='pca',
        random_state=random_state
    ).fit_transform(X_pca)

    return X_tsne


def plot_tsne(X_tsne, labels, model_name, class_names=None, save=True):
    """
    Plot t-SNE visualization.

    Args:
        X_tsne: 2D numpy array after t-SNE
        labels: Class labels
        model_name: Name of the model
        class_names: Optional list of class names for legend
        save: Whether to save the figure
    """
    plt.figure(figsize=(10, 8))

    scatter = plt.scatter(
        X_tsne[:, 0], X_tsne[:, 1],
        c=labels,
        cmap='tab10',
        s=10,
        alpha=0.8
    )

    # Add legend
    if class_names is not None:
        handles, _ = scatter.legend_elements()
        legend = plt.legend(
            handles, class_names,
            title="Classes",
            loc='best',
            fontsize=8
        )
    else:
        legend = plt.legend(*scatter.legend_elements(), title="Classes")

    plt.gca().add_artist(legend)
    plt.title(f"t-SNE Visualization: {model_name}",
              fontsize=16, fontweight='bold')
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.tight_layout()

    if save:
        filename = f"tsne_{model_name}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {filename}")

    plt.show()
    plt.close()


def visualize_tsne_single_model(
    model_config,
    dataloader,
    max_samples=3000,
    n_components_pca=50,
    perplexity=40,
    class_names=None,
    device='cpu'
):
    """
    Visualize t-SNE for a single model.

    Args:
        model_config: Dict with 'model_type', 'checkpoint_path', 'name'
        dataloader: DataLoader for feature extraction
        max_samples: Maximum number of samples
        n_components_pca: Number of PCA components
        perplexity: t-SNE perplexity
        class_names: Optional list of class names
        device: Device to run on
    """
    model_name = model_config.get('name', 'model')

    print(f"\nProcessing: {model_name}")
    print("-" * 60)

    # Load backbone
    print("Loading backbone...")
    backbone, feature_dim = load_backbone_only(
        model_type=model_config['model_type'],
        checkpoint_path=model_config.get('checkpoint_path'),
        device=device,
        verbose=False
    )
    print(f"Feature dimension: {feature_dim}")

    # Extract features
    print("Extracting features...")
    features, labels = extract_features(
        backbone, dataloader, max_samples=max_samples, device=device
    )
    print(f"Extracted {len(features)} samples")

    # Compute t-SNE
    print("Computing t-SNE...")
    X_tsne = compute_tsne(
        features, n_components_pca=n_components_pca, perplexity=perplexity)

    # Plot
    print("Creating visualization...")
    plot_tsne(X_tsne, labels, model_name, class_names=class_names)

    print(f"✓ Completed {model_name}\n")


def visualize_tsne_multiple_models(
    model_configs,
    img_size=64,
    data_dir='../dataset/animal-10/',
    dataset_type='custom',
    max_samples=3000,
    n_components_pca=50,
    perplexity=40,
    batch_size=64,
    class_names=None,
    device='cpu'
):
    """
    Visualize t-SNE for multiple models.
    Each model gets its own saved image.

    Args:
        model_configs: List of dicts with model configurations
        img_size: Image size for transforms
        data_dir: Dataset directory
        dataset_type: Type of dataset ('custom', 'cifar10', etc.)
        max_samples: Maximum number of samples
        n_components_pca: Number of PCA components
        perplexity: t-SNE perplexity parameter
        batch_size: Batch size for feature extraction
        class_names: Optional list of class names for legend
        device: Device to run on
    """
    print(f"\n{'='*70}")
    print(f"MULTI-MODEL t-SNE VISUALIZATION - {len(model_configs)} models")
    print(f"{'='*70}\n")

    # Setup dataset (shared across all models)
    print("Loading dataset...")
    _, val_dataset = load_dataset(img_size, data_dir, dataset_type)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    print(f"Dataset size: {len(val_dataset)}\n")

    # Process each model
    for i, config in enumerate(model_configs, 1):
        print(f"[{i}/{len(model_configs)}]", end=" ")

        try:
            visualize_tsne_single_model(
                model_config=config,
                dataloader=val_loader,
                max_samples=max_samples,
                n_components_pca=n_components_pca,
                perplexity=perplexity,
                class_names=class_names,
                device=device
            )
        except Exception as e:
            print(f"✗ Error processing {config.get('name', 'model')}: {e}\n")

    print(f"{'='*70}")
    print(f"Completed t-SNE visualization for {len(model_configs)} models")
    print(f"{'='*70}\n")



if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # Optional: Define class names for better legend
    class_names = [
        'butterfly', 'cat', 'chicken', 'cow', 'dog',
        'elephant', 'horse', 'sheep', 'spider', 'squirrel'
    ]

    # Configure models to compare
    model_configs = [
        {
            'name': 'Contrastive_Pretrained',
            'model_type': 'contrastive',
            'checkpoint_path': './Models/Best/best_contrastive_IMAGENET-64-FULL.pth',
        },
        {
            'name': 'Contrastive_Finetuned',
            'model_type': 'contrastive_linear',
            'checkpoint_path': './Models/best_contrastive_SUPERVISED_1_0.pth',
        },
        {
            'name': 'Rotational_Pretrained',
            'model_type': 'rotational',
            'checkpoint_path': './Models/Best/best_rotational_IMAGENET-64-FULL.pth',
        },
        {
            'name': 'Rotational_Finetuned',
            'model_type': 'rotational_linear',
            'checkpoint_path': './Models/SUP_best_rotational_IMAGENET-64-FULL.pth',
        },
        {
            'name': 'Supervised_TinyCNN',
            'model_type': 'tinycnn',
            'checkpoint_path': './Models/Best/best_SUPERVISED_1_0.pth',
        }
    ]

    # Run t-SNE visualization for all models
    visualize_tsne_multiple_models(
        model_configs=model_configs,
        img_size=64,
        data_dir='../dataset/animal-10/',
        dataset_type='custom',
        max_samples=3000,
        n_components_pca=50,
        perplexity=40,
        batch_size=64,
        class_names=class_names,
        device=device
    )

    # Optional: Visualize single model with custom settings
    """
    visualize_tsne_single_model(
        model_config={
            'name': 'My_Model',
            'model_type': 'contrastive',
            'checkpoint_path': './Models/my_model.pth',
        },
        dataloader=val_loader,
        max_samples=5000,
        n_components_pca=100,
        perplexity=50,
        class_names=class_names,
        device=device
    )
    """
