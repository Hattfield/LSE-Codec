import compressai
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Bottleneck residual block with 192 -> 96 -> 192 channels."""

    def __init__(self):
        super().__init__()
        self.model_ = nn.Sequential(
            nn.Conv2d(in_channels=192, out_channels=96, kernel_size=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=96, out_channels=96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=96, out_channels=192, kernel_size=1),
            nn.LeakyReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model_(x) + x


class AttentionBlock(nn.Module):
    """Residual attention module used in the hyperprior analysis/synthesis transforms."""

    def __init__(self):
        super().__init__()
        self.main_ = nn.Sequential(
            ResBlock(),
            ResBlock(),
            ResBlock(),
        )
        self.significant_ = nn.Sequential(
            ResBlock(),
            ResBlock(),
            ResBlock(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.significant_(x) * self.main_(x)) + x


class AnalysisBlock(nn.Module):
    """Downsampling residual analysis block with GDN activation."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.ic_ = in_channels
        self.model1_ = nn.Sequential(
            nn.Conv2d(in_channels=self.ic_, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            compressai.layers.GDN(in_channels=192, inverse=False),
        )
        self.model2_ = nn.Sequential(
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
        )
        self.shortcut = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=self.ic_, out_channels=192, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.shortcut(x) + self.model1_(x)
        return y1 + self.model2_(y1)


class SynthesisBlock(nn.Module):
    """Upsampling residual synthesis block with inverse GDN activation."""

    def __init__(self):
        super().__init__()
        self.model1_ = nn.Sequential(
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
        )
        self.model2_ = nn.Sequential(
            nn.ConvTranspose2d(in_channels=192, out_channels=192, kernel_size=4, stride=2, padding=1),
            compressai.layers.GDN(in_channels=192, inverse=True),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
        )
        self.shortcut = nn.Sequential(
            nn.ConvTranspose2d(in_channels=192, out_channels=192, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = x + self.model1_(x)
        return self.shortcut(y1) + self.model2_(y1)


class Encoder(nn.Module):
    """Analysis transform mapping packed spike maps to 8x-downsampled latents."""

    def __init__(self):
        super().__init__()
        self.model_ = nn.Sequential(
            AnalysisBlock(in_channels=1),
            AnalysisBlock(in_channels=192),
            AttentionBlock(),
            AnalysisBlock(in_channels=192),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            AttentionBlock(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model_(x)


class Decoder(nn.Module):
    """Synthesis transform mapping latents back to full packed spatial resolution."""

    def __init__(self):
        super().__init__()
        self.model_ = nn.Sequential(
            AttentionBlock(),
            SynthesisBlock(),
            SynthesisBlock(),
            AttentionBlock(),
            SynthesisBlock(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model_(x)


class HyperEncoder(nn.Module):
    """Hyperprior encoder downsampling latents by 4x."""

    def __init__(self):
        super().__init__()
        self.model_ = nn.Sequential(
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model_(x)


class HyperDecoder(nn.Module):
    """Hyperprior decoder predicting Gaussian mean and scale for latent entropy coding."""

    def __init__(self):
        super().__init__()
        self.mu_ = nn.Sequential(
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(in_channels=192, out_channels=192, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(in_channels=192, out_channels=192, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1),
        )
        self.sigma_ = nn.Sequential(
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(in_channels=192, out_channels=192, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(in_channels=192, out_channels=192, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=192, out_channels=192, kernel_size=1),
        )

    def forward(self, x: torch.Tensor):
        return self.mu_(x), self.sigma_(x)
