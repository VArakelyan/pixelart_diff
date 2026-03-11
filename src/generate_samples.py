"""
Sample Generation and Evaluation Script
Generate and visualize samples from trained diffusion model.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import json
from tqdm import tqdm
import argparse

from diffusion_model import UNet, DiffusionModel


def denormalize(images):
    """Convert images from [-1, 1] to [0, 1]"""
    return torch.clamp((images + 1.0) / 2.0, 0, 1)


def save_image_grid(images, path, nrow=8, padding=2):
    """Save a grid of images"""
    from torchvision.utils import make_grid

    images = denormalize(images)
    grid = make_grid(images, nrow=nrow, padding=padding, normalize=False)
    grid = grid.permute(1, 2, 0).cpu().numpy()
    grid = (grid * 255).astype(np.uint8)

    Image.fromarray(grid).save(path)
    print(f"✓ Saved to {path}")


class SampleGenerator:
    """Generate and visualize samples from trained diffusion model"""

    def __init__(self, checkpoint_path, config_path, device='cuda'):
        self.device = device

        # Load config
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        # Load class mapping
        with open(self.config['class_map'], 'r') as f:
            maps = json.load(f)
            self.idx_to_class = {int(k): v for k, v in maps['idx_to_class'].items()}
            self.num_classes = len(self.idx_to_class)

        # Create model
        model = UNet(
            img_channels=3,
            base_channels=self.config['base_channels'],
            channel_mults=tuple(self.config['channel_mults']),
            num_res_blocks=self.config['num_res_blocks'],
            num_classes=self.num_classes
        ).to(device)

        self.diffusion = DiffusionModel(
            model=model,
            timesteps=self.config['timesteps'],
            device=device
        )

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Load EMA model if available
        if 'ema_model_state_dict' in checkpoint:
            self.diffusion.model.load_state_dict(checkpoint['ema_model_state_dict'])
            print("✓ Loaded EMA model weights")
        else:
            self.diffusion.model.load_state_dict(checkpoint['model_state_dict'])
            print("✓ Loaded model weights")

        self.diffusion.model.eval()

        self.img_size = self.config['target_size']
        print(f"Model loaded from epoch {checkpoint['epoch']}")
        print(f"Number of classes: {self.num_classes}")

    @torch.no_grad()
    def generate_samples(self, class_labels, num_samples=16):
        """Generate samples for given class labels"""
        if isinstance(class_labels, int):
            class_labels = torch.full((num_samples,), class_labels,
                                      dtype=torch.long, device=self.device)
        else:
            class_labels = torch.tensor(class_labels, dtype=torch.long, device=self.device)
            num_samples = len(class_labels)

        samples = self.diffusion.sample(
            batch_size=num_samples,
            class_labels=class_labels,
            img_shape=(3, self.img_size, self.img_size)
        )

        return samples

    def generate_class_grid(self, samples_per_class=8, save_path=None):
        """Generate a grid showing samples from each class"""
        all_samples = []

        print("Generating samples for each class...")
        for class_idx in tqdm(range(self.num_classes)):
            class_name = self.idx_to_class[class_idx]
            print(f"  Class {class_idx}: {class_name}")
            samples = self.generate_samples(class_idx, num_samples=samples_per_class)
            all_samples.append(samples)

        all_samples = torch.cat(all_samples, dim=0)

        if save_path:
            save_image_grid(all_samples, save_path, nrow=samples_per_class)

        return all_samples

    def visualize_generation_process(self, class_label, save_path=None, num_steps=10):
        """Visualize the denoising process"""
        print(f"Visualizing generation process for class {class_label}: {self.idx_to_class[class_label]}")

        # Start from noise
        x = torch.randn(1, 3, self.img_size, self.img_size, device=self.device)
        class_labels = torch.tensor([class_label], device=self.device)

        # Collect intermediate steps
        step_interval = self.diffusion.timesteps // num_steps
        intermediate_images = [x.clone()]

        for t in tqdm(reversed(range(self.diffusion.timesteps)), desc="Generating"):
            t_batch = torch.full((1,), t, device=self.device, dtype=torch.long)
            x = self.diffusion.p_sample(x, t_batch, class_labels)

            if t % step_interval == 0 and t > 0:
                intermediate_images.append(x.clone())

        # Add final image
        intermediate_images.append(x.clone())

        # Create visualization
        intermediate_images = torch.cat(intermediate_images, dim=0)

        if save_path:
            save_image_grid(intermediate_images, save_path, nrow=num_steps + 1)

        return intermediate_images

    def generate_diverse_samples(self, num_samples=64, save_path=None):
        """Generate diverse samples across all classes"""
        print(f"Generating {num_samples} diverse samples...")

        # Create balanced class labels
        samples_per_class = num_samples // self.num_classes
        class_labels = []
        for class_idx in range(self.num_classes):
            class_labels.extend([class_idx] * samples_per_class)

        # Add remaining samples
        remaining = num_samples - len(class_labels)
        class_labels.extend(np.random.randint(0, self.num_classes, remaining).tolist())

        # Generate samples
        class_labels = torch.tensor(class_labels, dtype=torch.long, device=self.device)
        samples = self.diffusion.sample(
            batch_size=num_samples,
            class_labels=class_labels,
            img_shape=(3, self.img_size, self.img_size)
        )

        if save_path:
            save_image_grid(samples, save_path, nrow=8)

        return samples


def main():
    """Main function for sample generation"""
    parser = argparse.ArgumentParser(description='Generate samples from trained diffusion model')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/pixelart_diffusion/checkpoint_best.pt',
                        help='Path to checkpoint')
    parser.add_argument('--config', type=str, default='checkpoints/pixelart_diffusion/config.json',
                        help='Path to config.json')
    parser.add_argument('--output_dir', type=str, default='generated_samples',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--samples_per_class', type=int, default=8,
                        help='Samples per class for class grid')
    parser.add_argument('--num_diverse', type=int, default=64,
                        help='Number of diverse samples to generate')

    args = parser.parse_args()

    # Set device
    device = args.device if torch.cuda.is_available() else 'cpu'
    if device != args.device:
        print(f"Warning: {args.device} not available, using {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Create generator
    print("\nLoading model...")
    generator = SampleGenerator(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=device
    )

    # 1. Generate class grid
    print("\n" + "=" * 60)
    print("1. GENERATING CLASS GRID")
    print("=" * 60)
    generator.generate_class_grid(
        samples_per_class=args.samples_per_class,
        save_path=output_dir / 'class_grid.png'
    )

    # 2. Visualize generation process for first few classes
    print("\n" + "=" * 60)
    print("2. VISUALIZING GENERATION PROCESS")
    print("=" * 60)
    for class_idx in range(min(3, generator.num_classes)):
        generator.visualize_generation_process(
            class_label=class_idx,
            save_path=output_dir / f'generation_process_class_{class_idx}.png',
            num_steps=10
        )

    # 3. Generate diverse samples
    print("\n" + "=" * 60)
    print("3. GENERATING DIVERSE SAMPLES")
    print("=" * 60)
    generator.generate_diverse_samples(
        num_samples=args.num_diverse,
        save_path=output_dir / 'diverse_samples.png'
    )

    print("\n" + "=" * 60)
    print(f"✓ All samples saved to {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()