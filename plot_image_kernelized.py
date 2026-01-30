import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import load_model, load_backbone_only
from dataset import load_dataset


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.hooks.append(
            self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(
            self.target_layer.register_full_backward_hook(backward_hook))

    def generate(self, input_image, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_image)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        loss = output[0, class_idx]
        loss.backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        cam = F.relu(cam)

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()

    def remove(self):
        for hook in self.hooks:
            hook.remove()


def visualize_multi_layer_grid(
    model_configs,
    layer_indices=[0, 2, 4],
    image_indices=[0, 1, 2],
    img_size=96,
    data_dir='../dataset/animal-10/',
    dataset_type='custom',
    device='cpu',
    save=True
):
    _, val_dataset = load_dataset(img_size, data_dir, dataset_type)
    n_models = len(model_configs)
    n_layers = len(layer_indices)
    n_images = len(image_indices)

    for img_idx in image_indices:
        sample_image, label = val_dataset[img_idx]
        input_tensor = sample_image.unsqueeze(
            0).to(device).requires_grad_(True)

        fig, axes = plt.subplots(
            n_layers, n_models, figsize=(4 * n_models, 4 * n_layers))
        if n_layers == 1 and n_models == 1:
            axes = np.array([[axes]])
        elif n_layers == 1 or n_models == 1:
            axes = axes.reshape(n_layers, n_models)

        for m_idx, config in enumerate(model_configs):
            model_name = config.get('name', f'M{m_idx}')

            if config.get('use_backbone_only', False):
                model, _ = load_backbone_only(config['model_type'], config.get(
                    'checkpoint_path'), device=device, verbose=False)
            else:
                model = load_model(config['model_type'], config.get(
                    'checkpoint_path'), config.get('num_classes', 10), device=device, verbose=False)

            model.eval()
            conv_layers = [
                m for m in model.modules() if isinstance(m, nn.Conv2d)]
            print(conv_layers)
            for l_sub_idx, l_idx in enumerate(layer_indices):
                if l_idx >= len(conv_layers):
                    axes[l_sub_idx, m_idx].axis('off')
                    continue

                target_layer = conv_layers[l_idx]
                cam_extractor = GradCAM(model, target_layer)

                try:
                    heatmap = cam_extractor.generate(input_tensor)

                    img_np = sample_image.permute(1, 2, 0).cpu().numpy()
                    img_np = (
                        img_np * np.array([0.229, 0.224, 0.225])) + np.array([0.485, 0.456, 0.406])
                    img_np = np.clip(img_np, 0, 1)

                    axes[l_sub_idx, m_idx].imshow(img_np)
                    axes[l_sub_idx, m_idx].imshow(
                        heatmap, cmap='jet', alpha=0.5, extent=(0, img_size, img_size, 0))

                    if l_sub_idx == 0:
                        axes[l_sub_idx, m_idx].set_title(
                            f"{model_name}", fontweight='bold')
                    if m_idx == 0:
                        axes[l_sub_idx, m_idx].set_ylabel(
                            f"Layer {l_idx}", fontweight='bold', rotation=0, labelpad=40)

                    axes[l_sub_idx, m_idx].set_xticks([])
                    axes[l_sub_idx, m_idx].set_yticks([])

                except Exception as e:
                    print(f"Error processing {model_name} Layer {l_idx}: {e}")
                finally:
                    cam_extractor.remove()

        plt.suptitle(
            f'Grad-CAM Comparison (Image Index: {img_idx})', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save:
            plt.savefig(
                f'gradcam_comparison_img{img_idx}.png', dpi=200, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    configs = [
        {'name': 'Contrastive', 'model_type': 'contrastive', 'checkpoint_path':
            './Models/best_contrastive_IMAGENET-96-FULL-2.pth', 'use_backbone_only': True},
        {'name': 'Rotational', 'model_type': 'rotational', 'checkpoint_path':
            './Models/best_rotational_IMAGENET-96-FULL.pth', 'use_backbone_only': True},
        {
            'name': 'Contrastive_Finetuned',
            'model_type': 'contrastive_linear',
            'checkpoint_path': './Models/finetuned_contrastive_unfrozen.pth',
            'use_backbone_only': True
        },
        {
            'name': 'Rotational_Finetuned',
            'model_type': 'rotational_linear',
            'checkpoint_path': './Models/finetuned_rotational_unfrozen.pth',
            'use_backbone_only': True

        },
        {'name': 'Supervised', 'model_type': 'tinycnn',
            'checkpoint_path': './Models/finetuned_supervised_scratch.pth', 'num_classes': 10},

    ]

    visualize_multi_layer_grid(
        model_configs=configs,
        layer_indices=[0, 4, 10, 14],
        image_indices=[350, 30, 150, 89, 240, 96, 1790, 123, 3777],
        img_size=96,
        device=device
    )
