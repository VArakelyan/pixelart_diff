"""
Diffusion Model Implementation for Pixel Art Generation
Complete DDPM (Denoising Diffusion Probabilistic Model) with class conditioning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal embeddings for timesteps"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with time and class conditioning"""

    def __init__(self, in_channels, out_channels, time_emb_dim, class_emb_dim, dropout=0.1):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1)
        )

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )

        self.class_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(class_emb_dim, out_channels)
        )

        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )

        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time_emb, class_emb):
        h = self.conv1(x)

        # Add time conditioning
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]

        # Add class conditioning
        class_emb = self.class_mlp(class_emb)
        h = h + class_emb[:, :, None, None]

        h = self.conv2(h)

        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    """Self-attention block"""

    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        x_norm = self.norm(x)
        qkv = self.qkv(x_norm)
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(b, self.num_heads, c // self.num_heads, h * w).transpose(2, 3)
        k = k.view(b, self.num_heads, c // self.num_heads, h * w).transpose(2, 3)
        v = v.view(b, self.num_heads, c // self.num_heads, h * w).transpose(2, 3)

        attn = F.softmax(q @ k.transpose(-2, -1) / math.sqrt(c // self.num_heads), dim=-1)
        out = attn @ v
        out = out.transpose(2, 3).contiguous().view(b, c, h, w)

        return x + self.proj(out)


class UNet(nn.Module):
    """U-Net architecture for diffusion model with class conditioning"""

    def __init__(self, img_channels=3, base_channels=64, channel_mults=(1, 2, 4, 8),
                 num_res_blocks=2, time_emb_dim=256, num_classes=10, dropout=0.1):
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )

        # Class embedding
        self.class_emb = nn.Embedding(num_classes, time_emb_dim)

        # Initial convolution
        self.init_conv = nn.Conv2d(img_channels, base_channels, 3, padding=1)

        # Downsampling
        self.downs = nn.ModuleList()
        channels = [base_channels]
        in_ch = base_channels

        for mult in channel_mults:
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                self.downs.append(ResidualBlock(in_ch, out_ch, time_emb_dim, time_emb_dim, dropout))
                in_ch = out_ch
                channels.append(in_ch)

            if mult != channel_mults[-1]:
                self.downs.append(nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1))
                channels.append(in_ch)

        # Middle
        self.middle = nn.ModuleList([
            ResidualBlock(in_ch, in_ch, time_emb_dim, time_emb_dim, dropout),
            AttentionBlock(in_ch),
            ResidualBlock(in_ch, in_ch, time_emb_dim, time_emb_dim, dropout)
        ])

        # Upsampling
        self.ups = nn.ModuleList()

        for mult in reversed(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks + 1):
                self.ups.append(ResidualBlock(in_ch + channels.pop(), out_ch, time_emb_dim, time_emb_dim, dropout))
                in_ch = out_ch

            if mult != channel_mults[0]:
                self.ups.append(nn.ConvTranspose2d(in_ch, in_ch, 4, stride=2, padding=1))

        # Final convolution
        self.final_conv = nn.Sequential(
            nn.GroupNorm(8, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, img_channels, 3, padding=1)
        )

    def forward(self, x, t, class_labels):
        # Time embedding
        time_emb = self.time_mlp(t)

        # Class embedding
        class_emb = self.class_emb(class_labels)

        # Initial conv
        x = self.init_conv(x)

        # Downsampling with skip connections
        skips = [x]
        for layer in self.downs:
            if isinstance(layer, ResidualBlock):
                x = layer(x, time_emb, class_emb)
            else:
                x = layer(x)
            skips.append(x)

        # Middle
        for layer in self.middle:
            if isinstance(layer, ResidualBlock):
                x = layer(x, time_emb, class_emb)
            else:
                x = layer(x)

        # Upsampling with skip connections
        for layer in self.ups:
            if isinstance(layer, ResidualBlock):
                x = torch.cat([x, skips.pop()], dim=1)
                x = layer(x, time_emb, class_emb)
            else:
                x = layer(x)

        return self.final_conv(x)


class DiffusionModel:
    """DDPM Diffusion Model with class conditioning"""

    def __init__(self, model, timesteps=1000, beta_start=0.0001, beta_end=0.02, device='cuda'):
        self.model = model
        self.timesteps = timesteps
        self.device = device

        # Define beta schedule
        self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # Calculations for diffusion q(x_t | x_{t-1})
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion process: add noise to images"""
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    @torch.no_grad()
    def p_sample(self, x, t, class_labels):
        """Single reverse diffusion step"""
        betas_t = self.betas[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t].view(-1, 1, 1, 1)

        # Predict noise
        pred_noise = self.model(x, t, class_labels)

        # Compute mean
        model_mean = sqrt_recip_alphas_t * (x - betas_t * pred_noise / sqrt_one_minus_alphas_cumprod_t)

        if t[0] == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t].view(-1, 1, 1, 1)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, batch_size, class_labels, img_shape):
        """Generate samples through reverse diffusion"""
        self.model.eval()

        # Start from random noise
        x = torch.randn(batch_size, *img_shape).to(self.device)

        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            x = self.p_sample(x, t_batch, class_labels)

        return x

    def train_step(self, x_start, class_labels):
        """Single training step"""
        batch_size = x_start.shape[0]

        # Sample random timesteps
        t = torch.randint(0, self.timesteps, (batch_size,), device=self.device).long()

        # Sample noise
        noise = torch.randn_like(x_start)

        # Add noise to images
        x_noisy = self.q_sample(x_start, t, noise)

        # Predict noise
        pred_noise = self.model(x_noisy, t, class_labels)

        # Calculate loss
        loss = F.mse_loss(pred_noise, noise)

        return loss


if __name__ == "__main__":
    # Quick test
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = UNet(
        img_channels=3,
        base_channels=64,
        channel_mults=(1, 2, 4, 8),
        num_res_blocks=2,
        num_classes=10
    ).to(device)

    diffusion = DiffusionModel(model, timesteps=1000, device=device)

    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Device: {device}")

    # Test forward pass
    x = torch.randn(4, 3, 32, 32).to(device)
    t = torch.randint(0, 1000, (4,)).to(device)
    labels = torch.randint(0, 10, (4,)).to(device)

    output = model(x, t, labels)
    print(f"Test output shape: {output.shape}")