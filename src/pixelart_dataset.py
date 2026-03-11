"""
Pixel Art Dataset Loader
Custom PyTorch Dataset for pixel art images with class labels
"""

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
import pandas as pd
import numpy as np
from pathlib import Path
import json
from torchvision import transforms


class PixelArtDataset(Dataset):
    """
    Custom Dataset for pixel art images with class labels.
    Handles the dataset structure from your data loading code.
    """

    def __init__(self,
                 index_csv_path,
                 class_map_json_path,
                 target_size=32,
                 normalize=True,
                 swap_rb=True,
                 composite_on_white=True,
                 augment=False):
        """
        Args:
            index_csv_path: Path to dataset_index.csv
            class_map_json_path: Path to class_to_idx.json
            target_size: Resize images to (target_size, target_size)
            normalize: If True, normalize images to [-1, 1], else [0, 1]
            swap_rb: Fix BGR issue by swapping red and blue channels
            composite_on_white: Composite RGBA images on white background
            augment: Apply data augmentation (random flip, rotation)
        """
        self.df = pd.read_csv(index_csv_path)

        with open(class_map_json_path, 'r') as f:
            maps = json.load(f)
            self.class_to_idx = maps['class_to_idx']
            self.idx_to_class = {int(k): v for k, v in maps['idx_to_class'].items()}

        self.target_size = target_size
        self.normalize = normalize
        self.swap_rb = swap_rb
        self.composite_on_white = composite_on_white
        self.augment = augment
        self.num_classes = len(self.class_to_idx)

        # Build transforms
        self.build_transforms()

        print(f"Loaded {len(self.df)} images across {self.num_classes} classes")

    def build_transforms(self):
        """Build image transformation pipeline"""
        transform_list = []

        # Resize
        transform_list.append(transforms.Resize(
            (self.target_size, self.target_size),
            interpolation=transforms.InterpolationMode.NEAREST  # Best for pixel art
        ))

        # Augmentation
        if self.augment:
            transform_list.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15, interpolation=transforms.InterpolationMode.NEAREST),
            ])

        # Convert to tensor
        transform_list.append(transforms.ToTensor())

        # Normalize to [-1, 1] for diffusion models (better than [0, 1])
        if self.normalize:
            transform_list.append(transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]))

        self.transform = transforms.Compose(transform_list)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['path']
        class_idx = row['class_idx']

        # Load and preprocess image
        with Image.open(img_path) as im:
            # Normalize orientation from EXIF
            im = ImageOps.exif_transpose(im)

            # Force RGBA for consistent handling
            im = im.convert("RGBA")

            # Composite on white background if needed
            if self.composite_on_white:
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im)

            # Convert to RGB
            im = im.convert("RGB")

            # Get numpy array
            arr = np.asarray(im, dtype=np.uint8)

            # Fix BGR issue if needed
            if self.swap_rb:
                arr = arr[..., [2, 1, 0]]

            # Convert back to PIL for transforms
            im = Image.fromarray(arr)

        # Apply transforms
        image = self.transform(im)

        return image, class_idx

    def get_class_name(self, class_idx):
        """Get class name from index"""
        return self.idx_to_class[class_idx]

    def get_class_distribution(self):
        """Get distribution of classes in dataset"""
        return self.df['class_idx'].value_counts().sort_index()


def create_dataloaders(index_csv_path,
                       class_map_json_path,
                       batch_size=32,
                       target_size=32,
                       train_split=0.9,
                       augment_train=True,
                       num_workers=4,
                       seed=42):
    """
    Create train and validation dataloaders with proper splitting.

    Returns:
        train_loader, val_loader, num_classes
    """
    # Load full dataset
    full_dataset = PixelArtDataset(
        index_csv_path=index_csv_path,
        class_map_json_path=class_map_json_path,
        target_size=target_size,
        normalize=True,
        augment=False  # Will set per split
    )

    num_classes = full_dataset.num_classes

    # Split indices
    dataset_size = len(full_dataset)
    indices = list(range(dataset_size))

    # Shuffle with seed
    np.random.seed(seed)
    np.random.shuffle(indices)

    split_idx = int(train_split * dataset_size)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]

    print(f"Train samples: {len(train_indices)}, Val samples: {len(val_indices)}")

    # Create train dataset with augmentation
    train_dataset = PixelArtDataset(
        index_csv_path=index_csv_path,
        class_map_json_path=class_map_json_path,
        target_size=target_size,
        normalize=True,
        augment=augment_train
    )
    train_subset = torch.utils.data.Subset(train_dataset, train_indices)

    # Create val dataset without augmentation
    val_dataset = PixelArtDataset(
        index_csv_path=index_csv_path,
        class_map_json_path=class_map_json_path,
        target_size=target_size,
        normalize=True,
        augment=False
    )
    val_subset = torch.utils.data.Subset(val_dataset, val_indices)

    # Create dataloaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Important for batch norm stability
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, num_classes


if __name__ == "__main__":
    from pathlib import Path

    # Paths from your code
    CACHE_DIR = Path("../data/_cache")
    OUT_INDEX = CACHE_DIR / "dataset_index.csv"
    OUT_MAP = CACHE_DIR / "class_to_idx.json"

    # Create dataloaders
    train_loader, val_loader, num_classes = create_dataloaders(
        index_csv_path=OUT_INDEX,
        class_map_json_path=OUT_MAP,
        batch_size=32,
        target_size=32,  # Adjust to your needs (32, 64, etc.)
        train_split=0.9,
        augment_train=True,
        num_workers=4
    )

    print(f"Number of classes: {num_classes}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # Test loading a batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")  # Should be [batch_size, 3, target_size, target_size]
    print(f"Labels shape: {labels.shape}")  # Should be [batch_size]
    print(f"Image range: [{images.min():.2f}, {images.max():.2f}]")  # Should be [-1, 1]