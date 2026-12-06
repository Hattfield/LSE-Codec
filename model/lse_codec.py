from typing import Dict, Tuple

import torch
import torch.nn as nn

from dataload.preprocess import pack_bits, unpack_bits
from .entropy import DiscreteProbability_color
from .lossy_model import EnhancedPrior


class AttnBlock(nn.Module):
    """Multi-scale dilated convolution block with spatial gating."""

    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.model_ = nn.Sequential(
            nn.Conv2d(in_channels=in_c, out_channels=out_c, kernel_size=3, padding=1, dilation=1),
            nn.Conv2d(in_channels=out_c, out_channels=out_c, kernel_size=3, padding=2, dilation=2),
            nn.Conv2d(in_channels=out_c, out_channels=out_c, kernel_size=3, padding=5, dilation=5),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=out_c, out_channels=out_c, kernel_size=3, padding=1, dilation=1),
            nn.Conv2d(in_channels=out_c, out_channels=out_c, kernel_size=3, padding=2, dilation=2),
            nn.Conv2d(in_channels=out_c, out_channels=out_c, kernel_size=3, padding=5, dilation=5),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=out_c, out_channels=out_c, kernel_size=3, padding=1, dilation=1),
        )
        self.mapp = nn.Sequential(
            nn.Conv2d(in_channels=in_c, out_channels=out_c, kernel_size=3, stride=1, padding=1),
        )
        self.significance = nn.Sequential(
            nn.Conv2d(in_channels=in_c, out_channels=out_c, kernel_size=3, padding=1, dilation=1),
            nn.Conv2d(in_channels=out_c, out_channels=out_c, kernel_size=3, padding=2, dilation=2),
            nn.Conv2d(in_channels=out_c, out_channels=out_c, kernel_size=3, padding=5, dilation=5),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=out_c, out_channels=out_c, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.model_(x)
        x2 = self.significance(x)
        x3 = self.mapp(x)
        return x1 * x2 + x3


class LSECodec(nn.Module):
    """LSE-Codec: Arbitrary Frame-Rate Compliant Lossless Compression Model for Spike Cameras.

    Compresses single binary spike frames ``(B, 1, H, W)`` without temporal buffering:
    1. Packs each ``4 x 2`` spatial spike block into an 8-bit discrete symbol in ``[0, 255]``.
    2. Extracts and entropy-codes latent priors via ``EnhancedPrior``.
    3. Predicts 256-way categorical distributions across 4 spatial sub-grids autoregressively
       and performs lossless arithmetic coding via ``DiscreteProbability_color``.
    """

    def __init__(self, block_size: Tuple[int, int] = (4, 2)):
        super().__init__()
        self.block_size = block_size
        self.lossy_codec = EnhancedPrior()
        self.conv_u = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(in_channels=192, out_channels=128, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=128, out_channels=64, kernel_size=3, padding=1),
        )
        self.conv_x1 = nn.Sequential(
            AttnBlock(in_c=64, out_c=128),
            AttnBlock(in_c=128, out_c=128),
            AttnBlock(in_c=128, out_c=256),
            nn.Softmax(dim=1),
        )
        self.conv_x2 = nn.Sequential(
            AttnBlock(in_c=128, out_c=128),
            AttnBlock(in_c=128, out_c=128),
            AttnBlock(in_c=128, out_c=256),
            nn.Softmax(dim=1),
        )
        self.conv_x3 = nn.Sequential(
            AttnBlock(in_c=192, out_c=192),
            AttnBlock(in_c=192, out_c=192),
            AttnBlock(in_c=192, out_c=256),
            nn.Softmax(dim=1),
        )
        self.conv_x4 = nn.Sequential(
            AttnBlock(in_c=256, out_c=256),
            AttnBlock(in_c=256, out_c=256),
            AttnBlock(in_c=256, out_c=256),
            nn.Softmax(dim=1),
        )
        self.x_entropy = DiscreteProbability_color()

    def forward(self, inputs: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch, _, h, w = inputs.shape
        num_pixels = batch * h * w

        with torch.no_grad():
            xx = pack_bits(inputs, self.block_size).float()
            x = (xx / 255.0) * 2.0 - 1.0

        x_temp = self.lossy_codec(x)
        bpp_y = torch.sum(-torch.log2(x_temp["likelihoods"]["y"])) / num_pixels
        bpp_z = torch.sum(-torch.log2(x_temp["likelihoods"]["z"])) / num_pixels

        u = self.conv_u(x_temp["x_mid"])

        x1 = xx[:, :, 0::2, 0::2]
        x2 = xx[:, :, 1::2, 0::2]
        x3 = xx[:, :, 0::2, 1::2]
        x4 = xx[:, :, 1::2, 1::2]

        p_x1 = self.conv_x1(u)
        bpp_x1 = torch.sum(-torch.log2(self.x_entropy(x1, p_x1))) / num_pixels

        u1 = torch.repeat_interleave(x[:, :, 0::2, 0::2], 64, dim=1)
        p_x2 = self.conv_x2(torch.cat((u, u1), dim=1))
        bpp_x2 = torch.sum(-torch.log2(self.x_entropy(x2, p_x2))) / num_pixels

        u2 = torch.repeat_interleave(x[:, :, 1::2, 0::2], 64, dim=1)
        p_x3 = self.conv_x3(torch.cat((u, u1, u2), dim=1))
        bpp_x3 = torch.sum(-torch.log2(self.x_entropy(x3, p_x3))) / num_pixels

        u3 = torch.repeat_interleave(x[:, :, 0::2, 1::2], 64, dim=1)
        p_x4 = self.conv_x4(torch.cat((u, u1, u2, u3), dim=1))
        bpp_x4 = torch.sum(-torch.log2(self.x_entropy(x4, p_x4))) / num_pixels

        bpp = bpp_x1 + bpp_x2 + bpp_x3 + bpp_x4 + bpp_y + bpp_z

        return {
            "bpp": bpp,
            "bpp_x1": bpp_x1,
            "bpp_x2": bpp_x2,
            "bpp_x3": bpp_x3,
            "bpp_x4": bpp_x4,
            "bpp_y": bpp_y,
            "bpp_z": bpp_z,
        }

    def compress(self, inputs: torch.Tensor) -> Dict[str, object]:
        _, _, h, w = inputs.shape

        xx = pack_bits(inputs, self.block_size).float()
        x = (xx / 255.0) * 2.0 - 1.0

        x_str = self.lossy_codec.compress(x)
        x_temp = self.lossy_codec.decompress(
            x_str["strings"], x_str["z_shape"], x_str["x_shape"]
        )
        u = self.conv_u(x_temp["x_mid"])

        x1 = xx[:, :, 0::2, 0::2]
        x2 = xx[:, :, 1::2, 0::2]
        x3 = xx[:, :, 0::2, 1::2]
        x4 = xx[:, :, 1::2, 1::2]

        p_x1 = self.conv_x1(u)
        x1_str = self.x_entropy.compress(x1, p_x1)

        u1 = torch.repeat_interleave(x[:, :, 0::2, 0::2], 64, dim=1)
        p_x2 = self.conv_x2(torch.cat((u, u1), dim=1))
        x2_str = self.x_entropy.compress(x2, p_x2)

        u2 = torch.repeat_interleave(x[:, :, 1::2, 0::2], 64, dim=1)
        p_x3 = self.conv_x3(torch.cat((u, u1, u2), dim=1))
        x3_str = self.x_entropy.compress(x3, p_x3)

        u3 = torch.repeat_interleave(x[:, :, 0::2, 1::2], 64, dim=1)
        p_x4 = self.conv_x4(torch.cat((u, u1, u2, u3), dim=1))
        x4_str = self.x_entropy.compress(x4, p_x4)

        return {
            "x1_str": x1_str,
            "x2_str": x2_str,
            "x3_str": x3_str,
            "x4_str": x4_str,
            "x_str": x_str,
            "h": h,
            "w": w,
        }

    def decompress(
        self,
        x1_str: bytes,
        x2_str: bytes,
        x3_str: bytes,
        x4_str: bytes,
        x_str: Dict[str, object],
        h: int,
        w: int,
    ) -> torch.Tensor:
        x_temp = self.lossy_codec.decompress(
            x_str["strings"], x_str["z_shape"], x_str["x_shape"]
        )
        x_mid = x_temp["x_mid"]
        batch, _, hh, ww = x_mid.shape

        u = self.conv_u(x_mid)

        p_x1 = self.conv_x1(u)
        x1 = self.x_entropy.decompress(x1_str, p_x1)

        u1 = torch.repeat_interleave((x1 / 255.0) * 2.0 - 1.0, 64, dim=1)
        p_x2 = self.conv_x2(torch.cat((u, u1), dim=1))
        x2 = self.x_entropy.decompress(x2_str, p_x2)

        u2 = torch.repeat_interleave((x2 / 255.0) * 2.0 - 1.0, 64, dim=1)
        p_x3 = self.conv_x3(torch.cat((u, u1, u2), dim=1))
        x3 = self.x_entropy.decompress(x3_str, p_x3)

        u3 = torch.repeat_interleave((x3 / 255.0) * 2.0 - 1.0, 64, dim=1)
        p_x4 = self.conv_x4(torch.cat((u, u1, u2, u3), dim=1))
        x4 = self.x_entropy.decompress(x4_str, p_x4)

        x = torch.empty(size=(batch, 1, hh, ww), dtype=torch.int16, device=x_mid.device)
        x[:, :, 0::2, 0::2] = x1
        x[:, :, 1::2, 0::2] = x2
        x[:, :, 0::2, 1::2] = x3
        x[:, :, 1::2, 1::2] = x4

        x = unpack_bits(x, self.block_size)
        _, _, out_h, out_w = x.shape
        top = (out_h - h) // 2
        left = (out_w - w) // 2
        return x[:, :, top : top + h, left : left + w]


# Backward-compatible alias for the original class name.
PFModel = LSECodec
