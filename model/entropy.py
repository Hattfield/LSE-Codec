import torch
import torch.nn as nn
import torchac

from .utils import lower_bound


class DiscreteProbability_color(nn.Module):
    """256-way discrete categorical entropy model backed by torchac arithmetic coding."""

    def __init__(self, likelihood_bound: float = 1e-9):
        super().__init__()
        self._likelihood_bound = likelihood_bound

    def forward(self, inputs: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Compute symbol likelihoods for integer inputs in [0, 255].

        Args:
            inputs: Tensor of shape ``(B, 1, H, W)`` with integer values in ``[0, 255]``.
            p: Probability distribution of shape ``(B, 256, H, W)``.

        Returns:
            Likelihood tensor of shape ``(B, 1, H, W)``.
        """
        pos = torch.round(inputs.detach()).to(torch.int64)
        likelihood = p.gather(1, pos)
        likelihood = lower_bound(likelihood, self._likelihood_bound)
        return likelihood

    @staticmethod
    def _build_cdf(p: torch.Tensor) -> torch.Tensor:
        """Convert PMF tensor ``(B, 256, H, W)`` to normalized CPU CDF ``(B, 1, H, W, 257)``."""
        batch, _, height, width = p.shape
        output_cdf = torch.zeros(
            (batch, 1, height, width, 257), dtype=torch.float32, device=p.device
        )
        output_cdf[:, :, :, :, 1:] = (
            p.cumsum(dim=1).permute(0, 2, 3, 1).unsqueeze(dim=1)
        )
        max_val = output_cdf.max(dim=-1, keepdim=True)[0]
        return (output_cdf / max_val).cpu()

    def compress(self, inputs: torch.Tensor, p: torch.Tensor) -> bytes:
        """Arithmetic-encode discrete symbols ``inputs`` under distribution ``p``."""
        sym = torch.round(inputs).to(torch.int16).cpu()
        output_cdf = self._build_cdf(p)
        return torchac.encode_float_cdf(output_cdf, sym, check_input_bounds=True)

    def decompress(self, byte_stream: bytes, p: torch.Tensor) -> torch.Tensor:
        """Arithmetic-decode discrete symbols from ``byte_stream`` under distribution ``p``."""
        output_cdf = self._build_cdf(p)
        sym_out = torchac.decode_float_cdf(output_cdf, byte_stream)
        return sym_out.to(dtype=torch.int16, device=p.device)
