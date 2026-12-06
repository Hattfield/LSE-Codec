from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.models import CompressionModel

from .spkmodel import Decoder, Encoder, HyperDecoder, HyperEncoder


class EnhancedPrior(CompressionModel):
    """Hyperprior-based latent prior extractor for LSE-Codec."""

    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.dec = Decoder()
        self.enc_hyper = HyperEncoder()
        self.dec_hyper = HyperDecoder()
        # Kept for pretrained checkpoint state_dict compatibility.
        self.conv_x = nn.Sequential(
            nn.ConvTranspose2d(in_channels=192, out_channels=1, kernel_size=4, stride=2, padding=1),
        )
        self.conv_xx = nn.Sequential(
            nn.Conv2d(in_channels=192, out_channels=48, kernel_size=1),
        )
        self.y_entropy = GaussianConditional(None)
        self.z_entropy = EntropyBottleneck(192)

    @staticmethod
    def _pad_to_multiple(x: torch.Tensor, multiple: int = 32) -> torch.Tensor:
        _, _, h, w = x.shape
        new_h = ((h + multiple - 1) // multiple) * multiple
        new_w = ((w + multiple - 1) // multiple) * multiple
        pad_left = (new_w - w) // 2
        pad_top = (new_h - h) // 2
        pad_shape = (pad_left, new_w - w - pad_left, pad_top, new_h - h - pad_top)
        return F.pad(x, pad=pad_shape, mode="replicate")

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        _, _, h, w = x.shape
        x_pad = self._pad_to_multiple(x, multiple=32)

        y = self.enc(x_pad)
        z = self.enc_hyper(y)

        z_hat, z_prob = self.z_entropy(z)
        mu1, sigma1 = self.dec_hyper(z_hat)
        y_hat, y_prob = self.y_entropy(y, sigma1, means=mu1)

        x_mid = self.dec(y_hat)
        x_mid = self.conv_xx(x_mid)
        x_mid = F.adaptive_avg_pool2d(x_mid, (h, w))

        return {
            "likelihoods": {"y": y_prob, "z": z_prob},
            "x_mid": x_mid,
        }

    def compress(self, x: torch.Tensor) -> Dict[str, object]:
        _, _, h, w = x.shape
        x_pad = self._pad_to_multiple(x, multiple=32)

        y = self.enc(x_pad)
        z = self.enc_hyper(y)

        z_strings = self.z_entropy.compress(z)
        z_hat = self.z_entropy.decompress(z_strings, z.size()[-2:])

        mu1, sigma1 = self.dec_hyper(z_hat)
        indexes = self.y_entropy.build_indexes(sigma1)
        y_strings = self.y_entropy.compress(y, indexes, means=mu1)

        return {
            "strings": [y_strings, z_strings],
            "z_shape": z.size()[-2:],
            "x_shape": (h, w),
        }

    def decompress(
        self,
        strings: List,
        z_shape: Tuple[int, int],
        x_shape: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        assert isinstance(strings, list) and len(strings) == 2
        z_hat = self.z_entropy.decompress(strings[1], z_shape)
        mu1, sigma1 = self.dec_hyper(z_hat)
        indexes = self.y_entropy.build_indexes(sigma1)
        y_hat = self.y_entropy.decompress(strings[0], indexes, means=mu1)

        x_mid = self.dec(y_hat)
        x_mid = self.conv_xx(x_mid)
        x_mid = F.adaptive_avg_pool2d(x_mid, x_shape)
        return {"x_mid": x_mid}
