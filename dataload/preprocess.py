from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def get_spike_dat(
    path: str,
    frame_num: int = -1,
    height: int = 250,
    width: int = 400,
    flipud: bool = True,
) -> np.ndarray:
    """Read a binary spike camera stream (``.dat``) into a uint8 array of shape ``(T, H, W)``.

    Args:
        path: Path to the ``.dat`` spike file.
        frame_num: Number of frames to load; ``-1`` loads all available frames.
        height: Spatial height of each spike frame.
        width: Spatial width of each spike frame.
        flipud: Whether to vertically flip each frame (compensates for sensor inversion).

    Returns:
        Binary numpy array with values in ``{0, 1}`` and shape ``(T, height, width)``.
    """
    with open(path, "rb") as file_reader:
        raw_bytes = file_reader.read()

    video_seq = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_size = height * width
    bytes_per_frame = img_size // 8
    img_num = len(video_seq) // bytes_per_frame

    if frame_num == -1:
        frame_num = img_num
    elif frame_num > img_num:
        raise ValueError(
            f"Requested frame_num={frame_num} exceeds total frames ({img_num}) in {path}"
        )

    spike_matrix = np.zeros((frame_num, height, width), dtype=np.uint8)
    pix_id = np.arange(0, img_size).reshape((height, width))
    comparator = np.left_shift(1, np.mod(pix_id, 8))
    byte_id = pix_id // 8

    for img_id in range(frame_num):
        id_start = img_id * bytes_per_frame
        id_end = id_start + bytes_per_frame
        cur_info = video_seq[id_start:id_end]
        data = cur_info[byte_id]
        result = np.bitwise_and(data, comparator)
        frame = (result == comparator).astype(np.uint8)
        spike_matrix[img_id] = np.flipud(frame) if flipud else frame

    return spike_matrix


def save_spike_dat(path: str, spike_map: np.ndarray, flipud: bool = True) -> None:
    """Write a binary spike array of shape ``(T, H, W)`` to a ``.dat`` file."""
    t_frames, height, width = spike_map.shape
    if (height * width) % 8 != 0:
        raise ValueError(f"height * width ({height * width}) must be divisible by 8.")

    base = np.power(2, np.arange(8, dtype=np.uint8))
    with open(path, "wb") as fid:
        for img_id in range(t_frames):
            spike = np.flipud(spike_map[img_id]) if flipud else spike_map[img_id]
            spike = spike.reshape(-1, 8)
            packed = np.sum(spike * base, axis=1).astype(np.uint8)
            fid.write(packed.tobytes())


def pack_bits(x: torch.Tensor, block_size: Tuple[int, int] = (4, 2)) -> torch.Tensor:
    """Pack a binary spike tensor ``(B, 1, H, W)`` into an 8-bit tensor by ``(Hb, Wb)`` blocks.

    Pads spatial dimensions symmetrically (replicate mode) so that the packed spatial size
    is even in both height and width, enabling 2x2 sub-grid autoregressive coding.

    Args:
        x: Binary tensor of shape ``(B, 1, H, W)`` with entries in ``{0, 1}``.
        block_size: Spatial block dimensions ``(Hb, Wb)`` satisfying ``Hb * Wb == 8``.

    Returns:
        Packed ``torch.uint8`` tensor of shape ``(B, 1, H_pad // Hb, W_pad // Wb)``.
    """
    batch, channels, height, width = x.shape
    hb, wb = block_size
    if hb * wb != 8:
        raise ValueError(f"block_size must contain 8 elements, got {block_size}.")

    new_h = ((height + (hb * 2 - 1)) // (hb * 2)) * (hb * 2)
    new_w = ((width + (wb * 2 - 1)) // (wb * 2)) * (wb * 2)
    pad_left = (new_w - width) // 2
    pad_top = (new_h - height) // 2
    pad_shape = (pad_left, new_w - width - pad_left, pad_top, new_h - height - pad_top)

    x_pad = F.pad(x, pad=pad_shape, mode="replicate")
    x_blocks = x_pad.view(batch, channels, new_h // hb, hb, new_w // wb, wb)
    x_blocks = x_blocks.permute(0, 1, 2, 4, 3, 5).contiguous()
    x_blocks = x_blocks.view(batch, channels, new_h // hb, new_w // wb, 8)

    bits = torch.arange(7, -1, -1, device=x.device, dtype=torch.int32)
    weights = (2**bits).view(1, 1, 1, 1, 8)
    return (x_blocks * weights).sum(dim=-1).to(torch.uint8)


def unpack_bits(y: torch.Tensor, block_size: Tuple[int, int] = (4, 2)) -> torch.Tensor:
    """Inverse of ``pack_bits``: unpack an 8-bit tensor back to binary spikes ``(B, 1, H, W)``.

    Args:
        y: Packed integer tensor of shape ``(B, 1, H_packed, W_packed)`` with values in ``[0, 255]``.
        block_size: Spatial block dimensions ``(Hb, Wb)`` satisfying ``Hb * Wb == 8``.

    Returns:
        Binary ``torch.uint8`` tensor of shape ``(B, 1, H_packed * Hb, W_packed * Wb)``.
    """
    batch, channels, h_packed, w_packed = y.shape
    hb, wb = block_size
    if hb * wb != 8:
        raise ValueError(f"block_size must contain 8 elements, got {block_size}.")
    if channels != 1:
        raise ValueError(f"Input channel must be 1, got {channels}.")

    bits = torch.arange(7, -1, -1, device=y.device, dtype=torch.uint8)
    y_expanded = y.to(torch.uint8).unsqueeze(-1)
    masks = (1 << bits).view(1, 1, 1, 1, 8)
    x_bits = ((y_expanded & masks) != 0).to(torch.uint8)

    x_blocks = x_bits.view(batch, channels, h_packed, w_packed, hb, wb)
    x_blocks = x_blocks.permute(0, 1, 2, 4, 3, 5).contiguous()
    return x_blocks.view(batch, channels, h_packed * hb, w_packed * wb)
