import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from model import load_backbone_only
from dataset import load_dataset


def get_knn_excluding_self(query_feat, gallery_feats, query_idx, k=5):
    """Find k nearest neighbors excluding the query itself."""
    query_feat = F.normalize(query_feat, p=2, dim=1)
    gallery_feats = F.normalize(gallery_feats, p=2, dim=1)

    similarities = torch.mm(query_feat, gallery_feats.t())
    _, indices = torch.topk(similarities, k=k + 1, dim=1)

    filtered = [idx for idx in indices[0] if idx != query_idx][:k]
    return torch.tensor(filtered)


def extract_features(backbone, dataloader, max_samples=3000, device='cpu', normalize=True):
    """
    Extract features using a backbone model.

    Args:
        backbone: Backbone model (from load_backbone_only)
        dataloader: DataLoader for the dataset
        max_samples: Maximum number of samples to extract
        device: Device to run on
        normalize: Whether to L2-normalize features (recommended for similarity)

    Returns:
        features: Tensor of extracted features
        labels: Tensor of corresponding labels
    """
    features_list, labels_list = [], []

    backbone.eval()
    with torch.no_grad():
        for images, labels in dataloader:
            feats = backbone(images.to(device))
            feats = torch.flatten(feats, 1)

            # L2 normalize features if requested
            if normalize:
                feats = F.normalize(feats, p=2, dim=1)

            features_list.append(feats.cpu())
            labels_list.append(labels)

            if len(features_list) * dataloader.batch_size >= max_samples:
                break

    features = torch.cat(features_list)[:max_samples].to(device)
    labels = torch.cat(labels_list)[:max_samples]

    return features, labels


def compute_knn_for_queries(query_indices, gallery_feats, k=5):
    """Compute k nearest neighbors for multiple query indices."""
    neighbor_indices_list = []

    for q_idx in query_indices:
        q_feat = gallery_feats[q_idx].unsqueeze(0)
        neighbors = get_knn_excluding_self(q_feat, gallery_feats, q_idx, k=k)
        neighbor_indices_list.append(neighbors)

    return neighbor_indices_list


def debug_knn_quality(query_indices, neighbor_indices_list, labels, k=5):
    """
    Print statistics about KNN quality to debug poor results.

    Args:
        query_indices: Query image indices
        neighbor_indices_list: Neighbor indices for each query
        labels: All labels
        k: Number of neighbors
    """
    print("\n" + "=" * 60)
    print("KNN QUALITY DEBUG")
    print("=" * 60)

    total_same_class = 0
    total_neighbors = 0

    for q_idx, neighbors in zip(query_indices, neighbor_indices_list):
        query_label = labels[q_idx].item()
        neighbor_labels = [labels[n.item()].item() for n in neighbors[:k]]
        same_class = sum(1 for nl in neighbor_labels if nl == query_label)

        print(f"\nQuery {q_idx} (class {query_label}):")
        print(f"  Neighbor classes: {neighbor_labels}")
        print(f"  Same class: {same_class}/{k} ({same_class/k*100:.1f}%)")

        total_same_class += same_class
        total_neighbors += k

    accuracy = total_same_class / total_neighbors * 100
    print(f"\n{'='*60}")
    print(
        f"Overall KNN Accuracy: {accuracy:.1f}% ({total_same_class}/{total_neighbors})")
    print(f"{'='*60}\n")

    return accuracy


def plot_knn_grid(query_indices, neighbor_indices_list, dataset, model_name, k=5, save=True):
    """
    Plot KNN results in a grid: one row per query, showing query + k neighbors.
    """
    n_queries = len(query_indices)
    fig, axes = plt.subplots(n_queries, k + 1, figsize=(15, 3 * n_queries))

    if n_queries == 1:
        axes = axes.reshape(1, -1)

    for row, (q_idx, neighbor_indices) in enumerate(zip(query_indices, neighbor_indices_list)):
        query_img, _ = dataset[q_idx]
        imgs = [query_img] + [dataset[idx.item()][0]
                              for idx in neighbor_indices[:k]]
        titles = ["Query"] + [f"N{i+1}" for i in range(k)]

        for col, (img, title) in enumerate(zip(imgs, titles)):
            # Denormalize
            img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) + \
                torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)

            axes[row, col].imshow(img.permute(1, 2, 0).clamp(0, 1))
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis('off')

    plt.suptitle(f'KNN Results: {model_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save:
        filename = f"knn_{model_name}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {filename}")

    plt.show()
    plt.close()


def evaluate_knn_accuracy(
    backbone,
    dataloader,
    k_values=[1, 5, 10, 20],
    max_samples=None,
    device='cpu'
):
    """
    Evaluate KNN classification accuracy on the full validation set.

    Args:
        backbone: Backbone model for feature extraction
        dataloader: DataLoader for the dataset
        k_values: List of k values to evaluate
        max_samples: Maximum samples to evaluate (None = all)
        device: Device to run on

    Returns:
        dict: Accuracy for each k value
    """
    print("\n" + "=" * 60)
    print("KNN ACCURACY EVALUATION")
    print("=" * 60)

    # Extract features
    print("Extracting features from validation set...")
    features_list, labels_list = [], []

    backbone.eval()
    with torch.no_grad():
        for images, labels in dataloader:
            feats = backbone(images.to(device))
            feats = torch.flatten(feats, 1)
            feats = F.normalize(feats, p=2, dim=1)  # Always normalize for KNN

            features_list.append(feats.cpu())
            labels_list.append(labels)

            if max_samples and len(features_list) * dataloader.batch_size >= max_samples:
                break

    features = torch.cat(features_list)
    labels = torch.cat(labels_list)

    if max_samples:
        features = features[:max_samples]
        labels = labels[:max_samples]

    n_samples = len(features)
    print(f"Total samples: {n_samples}")

    # Move to device for faster computation
    features = features.to(device)
    labels = labels.to(device)

    # Compute pairwise similarities
    print("Computing similarity matrix...")
    similarities = torch.mm(features, features.t())

    # Evaluate for each k
    results = {}
    max_k = max(k_values)

    print(f"\nEvaluating KNN accuracy for k in {k_values}...")

    # Get top-k neighbors for all samples at once (excluding self)
    # Set diagonal to -inf to exclude self-similarity
    similarities.fill_diagonal_(-float('inf'))
    _, top_k_indices = torch.topk(similarities, k=max_k, dim=1)

    for k in k_values:
        correct = 0

        for i in range(n_samples):
            # Get k nearest neighbors
            neighbor_indices = top_k_indices[i, :k]
            neighbor_labels = labels[neighbor_indices]

            # Majority voting
            predicted_label = torch.mode(neighbor_labels)[0]

            if predicted_label == labels[i]:
                correct += 1

        accuracy = (correct / n_samples) * 100
        results[k] = accuracy
        print(f"  k={k:2d}: {accuracy:6.2f}% ({correct}/{n_samples})")

    print("=" * 60 + "\n")

    return results


def evaluate_multiple_models_knn(
    model_configs,
    img_size=64,
    data_dir='../dataset/animal-10/',
    dataset_type='custom',
    k_values=[1, 5, 10, 20],
    max_samples=None,
    batch_size=64,
    device='cpu'
):
    """
    Evaluate KNN accuracy for multiple models on the full validation set.

    Args:
        model_configs: List of model configurations
        img_size: Image size
        data_dir: Dataset directory
        dataset_type: Type of dataset
        k_values: List of k values to evaluate
        max_samples: Maximum samples to evaluate (None = all)
        batch_size: Batch size for feature extraction
        device: Device to run on

    Returns:
        dict: Results for each model {model_name: {k: accuracy}}
    """
    print(f"\n{'='*70}")
    print(f"MULTI-MODEL KNN ACCURACY EVALUATION - {len(model_configs)} models")
    print(f"{'='*70}\n")

    # Setup dataset
    print("Loading dataset...")
    _, val_dataset = load_dataset(img_size, data_dir, dataset_type)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    print(f"Dataset size: {len(val_dataset)}\n")

    all_results = {}

    # Evaluate each model
    for i, config in enumerate(model_configs, 1):
        model_name = config.get('name', f'model_{i}')
        print(f"[{i}/{len(model_configs)}] Evaluating: {model_name}")
        print("-" * 60)

        try:
            # Load backbone
            backbone, feature_dim = load_backbone_only(
                model_type=config['model_type'],
                checkpoint_path=config.get('checkpoint_path'),
                device=device,
                verbose=False
            )
            print(f"Feature dimension: {feature_dim}")

            # Evaluate KNN accuracy
            results = evaluate_knn_accuracy(
                backbone=backbone,
                dataloader=val_loader,
                k_values=k_values,
                max_samples=max_samples,
                device=device
            )

            all_results[model_name] = results

        except Exception as e:
            print(f"✗ Error evaluating {model_name}: {e}\n")
            all_results[model_name] = None

    # Print summary table
    print(f"\n{'='*70}")
    print("SUMMARY: KNN ACCURACY COMPARISON")
    print(f"{'='*70}")

    # Header
    header = f"{'Model':<30}"
    for k in k_values:
        header += f" | k={k:2d}"
    print(header)
    print("-" * 70)

    # Results
    for model_name, results in all_results.items():
        if results is None:
            row = f"{model_name:<30} | ERROR"
        else:
            row = f"{model_name:<30}"
            for k in k_values:
                row += f" | {results[k]:5.1f}%"
        print(row)

    print("=" * 70 + "\n")

    return all_results


def plot_knn_accuracy_comparison(results, save=True):
    """
    Plot KNN accuracy comparison across models.

    Args:
        results: Results from evaluate_multiple_models_knn
        save: Whether to save the plot
    """
    import matplotlib.pyplot as plt

    # Filter out failed models
    valid_results = {name: res for name,
                     res in results.items() if res is not None}

    if not valid_results:
        print("No valid results to plot")
        return

    # Extract data
    model_names = list(valid_results.keys())
    k_values = sorted(list(valid_results[model_names[0]].keys()))

    # Create plot
    plt.figure(figsize=(12, 6))

    for model_name in model_names:
        accuracies = [valid_results[model_name][k] for k in k_values]
        plt.plot(k_values, accuracies, marker='o',
                 linewidth=2, label=model_name)

    plt.xlabel('k (Number of Neighbors)', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('KNN Classification Accuracy Comparison',
              fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xticks(k_values)
    plt.ylim(0, 100)

    plt.tight_layout()

    if save:
        filename = "knn_accuracy_comparison.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {filename}")

    plt.show()
    plt.close()


def visualize_knn_single_model(
    model_config,
    dataset,
    dataloader,
    query_indices=None,
    k=5,
    n_queries=5,
    max_samples=3000,
    normalize_features=True,
    debug=True,
    device='cpu'
):
    """
    Visualize KNN for a single model.

    Args:
        normalize_features: Whether to L2-normalize features (highly recommended)
        debug: Whether to print KNN quality statistics

    Returns:
        query_indices used (for consistency across models)
    """
    model_name = model_config.get('name', 'model')

    print(f"\nProcessing: {model_name}")
    print("-" * 60)

    # Load backbone only
    print("Loading backbone...")
    backbone, feature_dim = load_backbone_only(
        model_type=model_config['model_type'],
        checkpoint_path=model_config.get('checkpoint_path'),
        device=device,
        verbose=False
    )
    print(f"Feature dimension: {feature_dim}")

    # Extract features
    print(f"Extracting features (normalize={normalize_features})...")
    gallery_feats, gallery_labels = extract_features(
        backbone, dataloader, max_samples=max_samples, device=device, normalize=normalize_features
    )
    print(f"Gallery size: {len(gallery_feats)}")
    print(
        f"Feature stats - Mean: {gallery_feats.mean().item():.4f}, Std: {gallery_feats.std().item():.4f}")

    # Select query indices
    if query_indices is None:
        query_indices = np.random.choice(
            len(gallery_feats), n_queries, replace=False)
        print(f"Selected random query indices: {query_indices}")
    else:
        print(f"Using provided query indices: {query_indices}")

    # Compute KNN
    print("Computing k-nearest neighbors...")
    neighbor_indices_list = compute_knn_for_queries(
        query_indices, gallery_feats, k=k)

    # Debug KNN quality
    if debug:
        debug_knn_quality(
            query_indices, neighbor_indices_list, gallery_labels, k=k)

    # Visualize
    print("Creating visualization...")
    plot_knn_grid(query_indices, neighbor_indices_list,
                  dataset, model_name, k=k)

    print(f"✓ Completed {model_name}\n")

    return query_indices


def visualize_knn_multiple_models(
    model_configs,
    img_size=64,
    data_dir='../dataset/animal-10/',
    dataset_type='custom',
    k=5,
    n_queries=5,
    query_indices=None,
    max_samples=3000,
    batch_size=64,
    normalize_features=True,
    debug=True,
    device='cpu'
):
    """
    Visualize KNN for multiple models using the SAME query images.
    Each model gets its own saved image.

    Args:
        normalize_features: Whether to L2-normalize features (highly recommended)
        debug: Whether to print KNN quality statistics for each model
    """
    print(f"\n{'='*70}")
    print(f"MULTI-MODEL KNN VISUALIZATION - {len(model_configs)} models")
    print(f"{'='*70}\n")

    # Setup dataset (shared across all models)
    print("Loading dataset...")
    _, val_dataset = load_dataset(img_size, data_dir, dataset_type)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    print(f"Dataset size: {len(val_dataset)}\n")

    # Process each model with consistent query indices
    shared_query_indices = query_indices

    for i, config in enumerate(model_configs, 1):
        print(f"[{i}/{len(model_configs)}]", end=" ")

        try:
            shared_query_indices = visualize_knn_single_model(
                model_config=config,
                dataset=val_dataset,
                dataloader=val_loader,
                query_indices=shared_query_indices,
                k=k,
                n_queries=n_queries,
                max_samples=max_samples,
                normalize_features=normalize_features,
                debug=debug,
                device=device
            )
        except Exception as e:
            print(f"✗ Error processing {config.get('name', 'model')}: {e}\n")

    print(f"{'='*70}")
    print(f"Completed KNN visualization for {len(model_configs)} models")
    print(f"All models used the same query images: {shared_query_indices}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    model_configs = [
        {
            'name': 'Contrastive_Pretrained',
            'model_type': 'contrastive',
            'checkpoint_path': './Models/best_contrastive_IMAGENET-96-FULL-2.pth',
        },
        {
            'name': 'Rotational_Pretrained',
            'model_type': 'rotational',
            'checkpoint_path': './Models/best_rotational_IMAGENET-96-FULL.pth',

        },
        {
            'name': 'Contrastive_Finetuned',
            'model_type': 'contrastive',
            'checkpoint_path': './Models/finetuned_contrastive_unfrozen.pth',
        },
        {
            'name': 'Rotational_Finetuned',
            'model_type': 'rotational',
            'checkpoint_path': './Models/finetuned_rotational_unfrozen.pth',

        },
        {
            'name': 'From Scratch',
            'model_type': 'tinycnn',
            'checkpoint_path': './Models/finetuned_supervised_scratch.pth',

        }
    ]
    # Run visualization
    visualize_knn_multiple_models(
        model_configs=model_configs,
        img_size=96,
        data_dir='../dataset/animal-10/',
        dataset_type='custom',
        k=10,
        n_queries=5,
        max_samples=500,
        batch_size=64,
        normalize_features=True,  # IMPORTANT: Enable normalization
        debug=True,  # Enable debugging output
        device=device
    )
    """
    data_dir = '../dataset/imagenet-1k-0/'
    dataset_type = 'custom'
    batch_size = 128
    backbone, _ = load_backbone_only(
        'rotational', './Models/best_rotational_IMAGENET-96-FULL-2.pth', device=device)
    _, val_dataset = load_dataset(96, data_dir, dataset_type)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    results = evaluate_knn_accuracy(
        backbone=backbone,
        dataloader=val_loader,
        k_values=[1, 5, 10, 20],
        device=device
    )

    # Optional: Use specific query images

    custom_queries = np.array([42, 123, 456, 789, 1001])

    visualize_knn_multiple_models(
        model_configs=model_configs[:3],
        img_size=64,
        data_dir='../dataset/animal-10/',
        dataset_type='custom',
        k=5,
        query_indices=custom_queries,
        max_samples=3000,
        device=device
    )
    """
