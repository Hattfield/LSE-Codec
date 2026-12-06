import os
import re
import struct
from typing import BinaryIO, Dict, Iterator, Tuple

import torch

from .lse_codec import LSECodec

MAGIC = b"LSEC"
VERSION = 1
FLAG_FLIPUD = 1 << 0

# Header: magic(4s), version(B), flags(B), height(H), width(H),
#         num_frames(I), x_shape_h(H), x_shape_w(H), z_shape_h(H), z_shape_w(H)
HEADER_STRUCT = struct.Struct("<4sBBHHIHHHH")
# Per-frame payload lengths: y, z, x1, x2, x3, x4
FRAME_LEN_STRUCT = struct.Struct("<6I")

_OLD_TO_NEW_EB_PATTERNS = (
    (re.compile(r"\._matrix(\d+)$"), r".matrices.\1"),
    (re.compile(r"\._bias(\d+)$"), r".biases.\1"),
    (re.compile(r"\._factor(\d+)$"), r".factors.\1"),
)
_NEW_TO_OLD_EB_PATTERNS = (
    (re.compile(r"\.matrices\.(\d+)$"), r"._matrix\1"),
    (re.compile(r"\.biases\.(\d+)$"), r"._bias\1"),
    (re.compile(r"\.factors\.(\d+)$"), r"._factor\1"),
)


def _remap_entropy_bottleneck_keys(
    state_dict: Dict[str, torch.Tensor],
    model_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Remap CompressAI EntropyBottleneck keys across versions (<=1.2.4 vs >=1.2.6)."""
    remapped: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key in model_dict:
            remapped[key] = value
            continue

        new_key = key
        for pattern, repl in _OLD_TO_NEW_EB_PATTERNS:
            candidate = pattern.sub(repl, new_key)
            if candidate != new_key:
                new_key = candidate
                break
        if new_key in model_dict:
            remapped[new_key] = value
            continue

        old_key = key
        for pattern, repl in _NEW_TO_OLD_EB_PATTERNS:
            candidate = pattern.sub(repl, old_key)
            if candidate != old_key:
                old_key = candidate
                break
        if old_key in model_dict:
            remapped[old_key] = value

    return remapped


def load_lse_codec(pretrain_path: str, device: torch.device) -> LSECodec:
    """Instantiate LSECodec, load checkpoint weights, and update entropy tables."""
    model = LSECodec()
    model.eval()
    model.to(device)

    try:
        pretrained_dict = torch.load(
            pretrain_path, map_location=device, weights_only=True
        )
    except TypeError:
        pretrained_dict = torch.load(pretrain_path, map_location=device)

    if isinstance(pretrained_dict, dict) and "state_dict" in pretrained_dict:
        pretrained_dict = pretrained_dict["state_dict"]

    model_dict = model.state_dict()
    matched = _remap_entropy_bottleneck_keys(pretrained_dict, model_dict)
    if len(matched) != len(model_dict):
        missing = sorted(set(model_dict.keys()) - set(matched.keys()))
        print(
            f"[WARNING] Matched {len(matched)}/{len(model_dict)} state_dict tensors "
            f"(missing {len(missing)}: {missing[:5]})",
            flush=True,
        )

    model_dict.update(matched)
    model.load_state_dict(model_dict)
    model.lossy_codec.update(force=True)
    return model


class BitstreamWriter:
    """Streaming writer for compact binary ``.lse`` spike bitstreams."""

    def __init__(
        self,
        path: str,
        height: int,
        width: int,
        num_frames: int,
        flipud: bool = True,
    ):
        self.path = path
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.flipud = flipud
        self._file: BinaryIO = None
        self._header_written = False
        self._frames_written = 0
        self.x_shape: Tuple[int, int] = (0, 0)
        self.z_shape: Tuple[int, int] = (0, 0)

    def __enter__(self) -> "BitstreamWriter":
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._file = open(self.path, "wb")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _write_header(
        self, x_shape: Tuple[int, int], z_shape: Tuple[int, int]
    ) -> None:
        flags = FLAG_FLIPUD if self.flipud else 0
        header = HEADER_STRUCT.pack(
            MAGIC,
            VERSION,
            flags,
            self.height,
            self.width,
            self.num_frames,
            x_shape[0],
            x_shape[1],
            z_shape[0],
            z_shape[1],
        )
        self._file.write(header)
        self.x_shape = tuple(x_shape)
        self.z_shape = tuple(z_shape)
        self._header_written = True

    def write_frame(self, compressed: Dict[str, object]) -> Tuple[int, int]:
        """Serialize one frame's compressed dictionary and return ``(latent_bytes, ar_bytes)``."""
        x_str = compressed["x_str"]
        x_shape = tuple(x_str["x_shape"])
        z_shape = tuple(x_str["z_shape"])

        if not self._header_written:
            self._write_header(x_shape, z_shape)
        elif x_shape != self.x_shape or z_shape != self.z_shape:
            raise ValueError(
                f"Inconsistent frame shapes: expected x_shape={self.x_shape}, z_shape={self.z_shape}, "
                f"got x_shape={x_shape}, z_shape={z_shape}."
            )

        y_bytes = x_str["strings"][0][0]
        z_bytes = x_str["strings"][1][0]
        x1_bytes = compressed["x1_str"]
        x2_bytes = compressed["x2_str"]
        x3_bytes = compressed["x3_str"]
        x4_bytes = compressed["x4_str"]

        self._file.write(
            FRAME_LEN_STRUCT.pack(
                len(y_bytes),
                len(z_bytes),
                len(x1_bytes),
                len(x2_bytes),
                len(x3_bytes),
                len(x4_bytes),
            )
        )
        self._file.write(y_bytes)
        self._file.write(z_bytes)
        self._file.write(x1_bytes)
        self._file.write(x2_bytes)
        self._file.write(x3_bytes)
        self._file.write(x4_bytes)
        self._frames_written += 1

        latent_bytes = len(y_bytes) + len(z_bytes)
        ar_bytes = len(x1_bytes) + len(x2_bytes) + len(x3_bytes) + len(x4_bytes)
        return latent_bytes, ar_bytes


class BitstreamReader:
    """Streaming reader for compact binary ``.lse`` spike bitstreams."""

    def __init__(self, path: str):
        self.path = path
        self._file: BinaryIO = None
        self.version: int = 0
        self.flipud: bool = True
        self.height: int = 0
        self.width: int = 0
        self.num_frames: int = 0
        self.x_shape: Tuple[int, int] = (0, 0)
        self.z_shape: Tuple[int, int] = (0, 0)

    def __enter__(self) -> "BitstreamReader":
        self._file = open(self.path, "rb")
        raw_header = self._file.read(HEADER_STRUCT.size)
        if len(raw_header) != HEADER_STRUCT.size:
            raise ValueError(f"Invalid or truncated bitstream header in {self.path}")

        (
            magic,
            version,
            flags,
            height,
            width,
            num_frames,
            x_h,
            x_w,
            z_h,
            z_w,
        ) = HEADER_STRUCT.unpack(raw_header)

        if magic != MAGIC:
            raise ValueError(f"Unrecognized bitstream magic {magic!r} in {self.path}")
        if version != VERSION:
            raise ValueError(f"Unsupported bitstream version {version} in {self.path}")

        self.version = version
        self.flipud = bool(flags & FLAG_FLIPUD)
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.x_shape = (x_h, x_w)
        self.z_shape = (z_h, z_w)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _read_exact(self, nbytes: int) -> bytes:
        data = self._file.read(nbytes)
        if len(data) != nbytes:
            raise EOFError(
                f"Unexpected end of bitstream in {self.path}: expected {nbytes} bytes, got {len(data)}"
            )
        return data

    def iter_frames(self) -> Iterator[Dict[str, object]]:
        """Yield compressed frame dicts compatible with ``LSECodec.decompress``."""
        for _ in range(self.num_frames):
            lengths = FRAME_LEN_STRUCT.unpack(self._read_exact(FRAME_LEN_STRUCT.size))
            len_y, len_z, len_x1, len_x2, len_x3, len_x4 = lengths

            y_bytes = self._read_exact(len_y)
            z_bytes = self._read_exact(len_z)
            x1_bytes = self._read_exact(len_x1)
            x2_bytes = self._read_exact(len_x2)
            x3_bytes = self._read_exact(len_x3)
            x4_bytes = self._read_exact(len_x4)

            yield {
                "x1_str": x1_bytes,
                "x2_str": x2_bytes,
                "x3_str": x3_bytes,
                "x4_str": x4_bytes,
                "x_str": {
                    "strings": [[y_bytes], [z_bytes]],
                    "z_shape": self.z_shape,
                    "x_shape": self.x_shape,
                },
                "h": self.height,
                "w": self.width,
            }
