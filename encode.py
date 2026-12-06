import argparse
import os
import random
import time

import numpy as np
import torch

from dataload.preprocess import get_spike_dat
from model.bitstream import BitstreamWriter, load_lse_codec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Encode a single binary spike .dat file into a lossless .lse bitstream"
    )
    parser.add_argument(
        "--pretrain",
        type=str,
        required=True,
        help="Path to the pretrained LSE-Codec checkpoint (.model)",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="Path to the input binary spike .dat file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        required=True,
        help="Path to the output compressed bitstream file (e.g., output.lse)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=250,
        help="Spatial height of each spike frame in the .dat file",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=400,
        help="Spatial width of each spike frame in the .dat file",
    )
    parser.add_argument(
        "--no_flipud",
        action="store_true",
        help="Disable vertical flip when reading the .dat file (stored in header for decoding)",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=-1,
        help="Maximum number of frames to encode (-1 encodes all frames)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Compute device ('cuda' or 'cpu')",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input .dat file not found: {args.input}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    flipud = not args.no_flipud

    spikes = get_spike_dat(
        args.input,
        frame_num=args.max_frames,
        height=args.height,
        width=args.width,
        flipud=flipud,
    )
    num_frames, height, width = spikes.shape
    if num_frames == 0:
        raise ValueError(f"No frames found in {args.input} for resolution {height}x{width}.")

    raw_bytes = num_frames * height * width // 8
    print(
        f"Encoding {args.input} ({num_frames} frames, {height}x{width}, {raw_bytes:,} B) -> {args.output}",
        flush=True,
    )

    model = load_lse_codec(args.pretrain, device)

    total_latent_bytes = 0
    total_ar_bytes = 0
    t_start = time.perf_counter()

    with BitstreamWriter(
        args.output,
        height=height,
        width=width,
        num_frames=num_frames,
        flipud=flipud,
    ) as writer:
        for i in range(num_frames):
            frame = (
                torch.from_numpy(spikes[i : i + 1])
                .float()
                .unsqueeze(dim=0)
                .to(device)
            )
            compressed = model.compress(frame)
            latent_b, ar_b = writer.write_frame(compressed)
            total_latent_bytes += latent_b
            total_ar_bytes += ar_b

    elapsed = time.perf_counter() - t_start
    file_bytes = os.path.getsize(args.output)
    payload_bytes = total_latent_bytes + total_ar_bytes
    file_bpp = file_bytes / raw_bytes
    payload_bpp = payload_bytes / raw_bytes
    cr = raw_bytes / file_bytes if file_bytes > 0 else float("inf")

    print(
        f"Encode complete | file: {file_bytes:,} B (bpp: {file_bpp:.6f}, CR: {cr:.2f}x) | "
        f"payload: {total_latent_bytes:,} + {total_ar_bytes:,} = {payload_bytes:,} B (bpp: {payload_bpp:.6f}) | "
        f"time: {elapsed:.2f}s ({elapsed / num_frames:.4f}s/frame)",
        flush=True,
    )


if __name__ == "__main__":
    main()
