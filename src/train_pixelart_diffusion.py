"""
Complete Training Script for Class-Conditional Pixel Art Diffusion Model
This integrates the diffusion model with your pixel art dataset.
"""

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import json
import sys

# Import your modules
from diffusion_model import UNet, DiffusionModel
from pixelart_dataset import create_dataloaders


def denormalize(images):
    """Convert images from [-1, 1] to [0, 1]"""
    return (images + 1.0) / 2.0


def save_image_grid(images, path, nrow=8):
    """Save a grid of images"""
    from torchvision.utils import make_grid

    images = denormalize(images)
    grid = make_grid(images, nrow=nrow, padding=2, normalize=False)
    grid = grid.permute(1, 2, 0).cpu().numpy()
    grid = (grid * 255).astype(np.uint8)

    Image.fromarray(grid).save(path)


class DiffusionTrainer:
    """Training wrapper for diffusion model"""

    def __init__(self,
                 diffusion,
                 train_loader,
                 val_loader,
                 num_classes,
                 lr=2e-4,
                 weight_decay=0.0,
                 ema_decay=0.9999,
                 log_dir="runs",
                 checkpoint_dir="checkpoints",
                 device='cuda'):

        self.diffusion = diffusion
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.device = device

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            diffusion.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=len(train_loader) * 100,  # Adjust based on total epochs
            eta_min=1e-6
        )

        # Exponential Moving Average for better sample quality
        self.ema_decay = ema_decay
        self.ema_model = self._create_ema_model()

        # Logging
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.log_dir)

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')

    def _create_ema_model(self):
        """Create EMA copy of model"""
        from copy import deepcopy
        ema_model = deepcopy(self.diffusion.model)
        ema_model.eval()
        for param in ema_model.parameters():
            param.requires_grad = False
        return ema_model

    def _update_ema(self):
        """Update EMA model parameters"""
        with torch.no_grad():
            for ema_param, param in zip(self.ema_model.parameters(),
                                        self.diffusion.model.parameters()):
                ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1 - self.ema_decay)

    def train_epoch(self):
        """Train for one epoch"""
        self.diffusion.model.train()
        epoch_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}")
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Training step
            self.optimizer.zero_grad()
            loss = self.diffusion.train_step(images, labels)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.diffusion.model.parameters(), 1.0)

            self.optimizer.step()
            self.scheduler.step()

            # Update EMA
            self._update_ema()

            # Logging
            epoch_loss += loss.item()
            self.global_step += 1

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
            })

            # Log to tensorboard
            if self.global_step % 10 == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], self.global_step)

        return epoch_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self):
        """Validate on validation set"""
        self.diffusion.model.eval()
        val_loss = 0.0

        for images, labels in tqdm(self.val_loader, desc="Validation"):
            images = images.to(self.device)
            labels = labels.to(self.device)

            loss = self.diffusion.train_step(images, labels)
            val_loss += loss.item()

        return val_loss / len(self.val_loader)

    @torch.no_grad()
    def generate_samples(self, num_samples_per_class=4, use_ema=True):
        """Generate sample images for each class"""
        model = self.ema_model if use_ema else self.diffusion.model
        original_model = self.diffusion.model

        if use_ema:
            self.diffusion.model = self.ema_model

        all_samples = []

        # Get target size from dataloader
        target_size = self.train_loader.dataset.dataset.target_size

        for class_idx in range(min(self.num_classes, 10)):  # Limit to 10 classes for visualization
            class_labels = torch.full((num_samples_per_class,), class_idx,
                                      device=self.device, dtype=torch.long)

            samples = self.diffusion.sample(
                batch_size=num_samples_per_class,
                class_labels=class_labels,
                img_shape=(3, target_size, target_size)
            )
            all_samples.append(samples)

        # Restore original model
        if use_ema:
            self.diffusion.model = original_model

        all_samples = torch.cat(all_samples, dim=0)
        return all_samples

    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.diffusion.model.state_dict(),
            'ema_model_state_dict': self.ema_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
        }

        # Save latest checkpoint
        latest_path = self.checkpoint_dir / 'checkpoint_latest.pt'
        torch.save(checkpoint, latest_path)

        # Save periodic checkpoint
        if (self.epoch + 1) % 10 == 0:
            epoch_path = self.checkpoint_dir / f'checkpoint_epoch_{self.epoch + 1}.pt'
            torch.save(checkpoint, epoch_path)

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'checkpoint_best.pt'
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model with val_loss={self.best_val_loss:.4f}")

    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.diffusion.model.load_state_dict(checkpoint['model_state_dict'])
        self.ema_model.load_state_dict(checkpoint['ema_model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']

        print(f"✓ Loaded checkpoint from epoch {self.epoch}")

    def train(self, epochs, sample_interval=5, validate_interval=1):
        """Main training loop"""
        print(f"Starting training for {epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")

        for epoch in range(self.epoch, epochs):
            self.epoch = epoch

            # Train
            train_loss = self.train_epoch()
            print(f"\nEpoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}")

            # Validate
            if (epoch + 1) % validate_interval == 0:
                val_loss = self.validate()
                print(f"Validation Loss: {val_loss:.4f}")

                self.writer.add_scalar('val/loss', val_loss, self.global_step)

                # Save best model
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss

                self.save_checkpoint(is_best=is_best)

            # Generate samples
            if (epoch + 1) % sample_interval == 0:
                print("Generating samples...")
                samples = self.generate_samples(num_samples_per_class=4, use_ema=True)

                # Save samples
                sample_path = self.checkpoint_dir / f'samples_epoch_{epoch + 1}.png'
                save_image_grid(samples, sample_path, nrow=4)
                print(f"✓ Saved samples to {sample_path}")

                # Log to tensorboard
                self.writer.add_images('samples', denormalize(samples), self.global_step, dataformats='NCHW')

        print("\n✓ Training complete!")
        self.writer.close()


def main():
    """Main training function"""
    # Configuration
    CONFIG = {
        # Data
        'index_csv': Path("data/_cache/dataset_index.csv"),
        'class_map': Path("data/_cache/class_to_idx.json"),
        'target_size': 32,  # Adjust based on your pixel art size
        'batch_size': 64,
        'num_workers': 4,

        # Model
        'base_channels': 64,
        'channel_mults': (1, 2, 4, 8),
        'num_res_blocks': 2,
        'timesteps': 1000,

        # Training
        'epochs': 100,
        'lr': 2e-4,
        'weight_decay': 0.0,
        'ema_decay': 0.9999,

        # Logging
        'log_dir': 'runs/pixelart_diffusion',
        'checkpoint_dir': 'checkpoints/pixelart_diffusion',
        'sample_interval': 5,
        'validate_interval': 1,

        # Device
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    # Save config
    config_path = Path(CONFIG['checkpoint_dir']) / 'config.json'
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, 'w') as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in CONFIG.items()},
                  f, indent=2)

    # Create dataloaders
    print("Loading dataset...")
    train_loader, val_loader, num_classes = create_dataloaders(
        index_csv_path=CONFIG['index_csv'],
        class_map_json_path=CONFIG['class_map'],
        batch_size=CONFIG['batch_size'],
        target_size=CONFIG['target_size'],
        train_split=0.9,
        augment_train=True,
        num_workers=CONFIG['num_workers']
    )

    # Create model
    print("\nCreating model...")
    model = UNet(
        img_channels=3,
        base_channels=CONFIG['base_channels'],
        channel_mults=CONFIG['channel_mults'],
        num_res_blocks=CONFIG['num_res_blocks'],
        num_classes=num_classes
    ).to(CONFIG['device'])

    diffusion = DiffusionModel(
        model=model,
        timesteps=CONFIG['timesteps'],
        device=CONFIG['device']
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Create trainer
    trainer = DiffusionTrainer(
        diffusion=diffusion,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        lr=CONFIG['lr'],
        weight_decay=CONFIG['weight_decay'],
        ema_decay=CONFIG['ema_decay'],
        log_dir=CONFIG['log_dir'],
        checkpoint_dir=CONFIG['checkpoint_dir'],
        device=CONFIG['device']
    )

    # Train
    trainer.train(
        epochs=CONFIG['epochs'],
        sample_interval=CONFIG['sample_interval'],
        validate_interval=CONFIG['validate_interval']
    )


if __name__ == "__main__":
    main()