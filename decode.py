import argparse
import os
import random
import time

import numpy as np
import torch

from dataload.preprocess import save_spike_dat
from model.bitstream import BitstreamReader, load_lse_codec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode an .lse bitstream back into a lossless binary spike .dat file"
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
        help="Path to the input compressed bitstream file (.lse)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        required=True,
        help="Path to the output reconstructed .dat spike file",
    )
    parser.add_argument(
        "--ref",
        type=str,
        default="",
        help="Optional path to the original .dat file to verify byte-exact lossless reconstruction",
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
        raise FileNotFoundError(f"Input bitstream file not found: {args.input}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_lse_codec(args.pretrain, device)

    t_start = time.perf_counter()
    with BitstreamReader(args.input) as reader:
        num_frames = reader.num_frames
        height = reader.height
        width = reader.width
        flipud = reader.flipud
        print(
            f"Decoding {args.input} ({num_frames} frames, {height}x{width}, flipud={flipud}) -> {args.output}",
            flush=True,
        )

        recon_spikes = np.zeros((num_frames, height, width), dtype=np.uint8)
        for i, frame_data in enumerate(reader.iter_frames()):
            recon = model.decompress(
                frame_data["x1_str"],
                frame_data["x2_str"],
                frame_data["x3_str"],
                frame_data["x4_str"],
                frame_data["x_str"],
                frame_data["h"],
                frame_data["w"],
            )
            recon_spikes[i] = recon[0, 0].cpu().numpy().astype(np.uint8)

    out_parent = os.path.dirname(os.path.abspath(args.output))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    save_spike_dat(args.output, recon_spikes, flipud=flipud)

    elapsed = time.perf_counter() - t_start
    out_bytes = os.path.getsize(args.output)
    print(
        f"Decode complete | output: {out_bytes:,} B ({num_frames} frames, {height}x{width}) | "
        f"time: {elapsed:.2f}s ({elapsed / num_frames:.4f}s/frame)",
        flush=True,
    )

    if args.ref:
        if not os.path.isfile(args.ref):
            raise FileNotFoundError(f"Reference .dat file not found: {args.ref}")
        with open(args.output, "rb") as f_dec, open(args.ref, "rb") as f_ref:
            dec_bytes = f_dec.read()
            ref_bytes = f_ref.read(len(dec_bytes))
        if dec_bytes == ref_bytes:
            print(
                f"[LOSSLESS VERIFIED] Decoded .dat matches {args.ref} byte-for-byte ({len(dec_bytes):,} B).",
                flush=True,
            )
        else:
            raise RuntimeError(
                f"[ERROR] Decoded output {args.output} does NOT match reference {args.ref}!"
            )


if __name__ == "__main__":
    main()
