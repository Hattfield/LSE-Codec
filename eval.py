import argparse
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataload.dataset import SpikeTestDataset, build_test_dataset
from model.bitstream import load_lse_codec
from model.lse_codec import LSECodec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate lossless spike compression with LSE-Codec on a dataset or a single .dat file"
    )
    parser.add_argument(
        "--pretrain",
        type=str,
        required=True,
        help="Path to the pretrained LSE-Codec checkpoint (.model)",
    )

    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a single spike .dat file to evaluate directly",
    )
    source_group.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Root directory of a test dataset (or a folder of .dat files with --dataset custom)",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="avs",
        choices=["avs", "r1", "pku_recon", "custom"],
        help="Evaluation benchmark preset when using --data_dir ('avs'/'r1' for AVS Dataset; ignored when --input is set)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=250,
        help="Frame height for --input or --dataset custom",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=400,
        help="Frame width for --input or --dataset custom",
    )
    parser.add_argument(
        "--no_flipud",
        action="store_true",
        help="Disable vertical flip when loading .dat files (for --input or --dataset custom)",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=-1,
        help="Maximum frames to evaluate per sequence (-1 evaluates all frames)",
    )
    parser.add_argument(
        "--skip_verify",
        action="store_true",
        help="Skip bit-exact lossless verification (only measure bitrate/speed)",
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
def evaluate(
    net: LSECodec,
    test_loader: DataLoader,
    device: torch.device,
    verify_lossless: bool = True,
) -> None:
    print("Evaluating...", flush=True)
    net.eval()

    total_bytes = 0
    total_latent_bytes = 0
    total_ar_bytes = 0
    total_raw_bytes = 0
    total_errors = 0
    total_frames = 0
    t_start = time.perf_counter()

    for frames, frame_paths in test_loader:
        frames = frames.to(device)
        seq_name = os.path.splitext(os.path.basename(frame_paths[0]))[0]
        _, num_frames, h, w = frames.shape
        raw_bytes = num_frames * h * w // 8

        seq_bytes = 0
        seq_latent_bytes = 0
        seq_ar_bytes = 0
        seq_enc_time = 0.0
        seq_dec_time = 0.0
        seq_errors = 0

        for i in range(num_frames):
            frame = frames[:, i : i + 1, :, :]

            t0 = time.perf_counter()
            compressed = net.compress(frame)
            t1 = time.perf_counter()
            seq_enc_time += t1 - t0

            x_str = compressed["x_str"]
            latent_bytes = len(x_str["strings"][0][0]) + len(x_str["strings"][1][0])
            ar_bytes = (
                len(compressed["x1_str"])
                + len(compressed["x2_str"])
                + len(compressed["x3_str"])
                + len(compressed["x4_str"])
            )
            seq_latent_bytes += latent_bytes
            seq_ar_bytes += ar_bytes
            seq_bytes += latent_bytes + ar_bytes

            recon = net.decompress(
                compressed["x1_str"],
                compressed["x2_str"],
                compressed["x3_str"],
                compressed["x4_str"],
                x_str,
                compressed["h"],
                compressed["w"],
            )
            t2 = time.perf_counter()
            seq_dec_time += t2 - t1

            if verify_lossless:
                x_tilde = recon[0, 0].cpu().numpy().astype(np.uint8)
                x_ori = torch.clamp(frames[0, i], min=0, max=1).cpu().numpy().astype(np.uint8)
                if not np.array_equal(x_tilde, x_ori):
                    diff = x_tilde.astype(np.int16) - x_ori.astype(np.int16)
                    mse = float(np.mean(diff**2))
                    seq_errors += 1
                    print(
                        f"[ERROR] {seq_name} frame {i} is NOT lossless! "
                        f"mse={mse:.6f}, min={diff.min()}, max={diff.max()}",
                        flush=True,
                    )

            total_frames += 1

        total_bytes += seq_bytes
        total_latent_bytes += seq_latent_bytes
        total_ar_bytes += seq_ar_bytes
        total_raw_bytes += raw_bytes
        total_errors += seq_errors

        seq_bpp = seq_bytes / raw_bytes
        seq_cr = raw_bytes / seq_bytes if seq_bytes > 0 else float("inf")
        enc_avg = seq_enc_time / num_frames
        dec_avg = seq_dec_time / num_frames
        status = "LOSSLESS" if seq_errors == 0 else f"FAILED ({seq_errors} frames)"
        print(
            f"[{status}] {seq_name:<22s} | raw: {raw_bytes:>10d} B | "
            f"compressed: {seq_latent_bytes:>7d} + {seq_ar_bytes:>9d} = {seq_bytes:>9d} B | "
            f"bpp: {seq_bpp:.6f} (CR: {seq_cr:.2f}x) | "
            f"time/frame: {enc_avg:.4f}s + {dec_avg:.4f}s = {enc_avg + dec_avg:.4f}s",
            flush=True,
        )

    elapsed = time.perf_counter() - t_start
    avg_bpp = total_bytes / total_raw_bytes
    avg_latent_bpp = total_latent_bytes / total_raw_bytes
    avg_ar_bpp = total_ar_bytes / total_raw_bytes
    avg_cr = total_raw_bytes / total_bytes if total_bytes > 0 else float("inf")

    print("-" * 100, flush=True)
    print(
        f"TOTAL ({total_frames} frames) | bpp: {avg_bpp:.6f} "
        f"(latent: {avg_latent_bpp:.6f}, ar: {avg_ar_bpp:.6f}) | "
        f"CR: {avg_cr:.2f}x | lossless_errors: {total_errors} | total_time: {elapsed:.2f}s",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    print(args, flush=True)
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.input is not None:
        if not os.path.isfile(args.input):
            raise FileNotFoundError(f"Input .dat file not found: {args.input}")
        test_dataset = SpikeTestDataset(
            root_dir=args.input,
            height=args.height,
            width=args.width,
            frame_num=args.max_frames,
            flipud=not args.no_flipud,
            dataset_name="single_file",
        )
    else:
        test_dataset = build_test_dataset(
            dataset_name=args.dataset,
            root_dir=args.data_dir,
            height=args.height,
            width=args.width,
            frame_num=args.max_frames,
            flipud=not args.no_flipud,
        )

    test_loader = DataLoader(
        dataset=test_dataset,
        shuffle=False,
        num_workers=1,
        batch_size=1,
    )

    print(f"Loading checkpoint from {args.pretrain}", flush=True)
    model = load_lse_codec(args.pretrain, device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of learnable parameters: {num_params:,}", flush=True)

    evaluate(model, test_loader, device, verify_lossless=not args.skip_verify)
    print("---------- Evaluation complete ----------", flush=True)


if __name__ == "__main__":
    main()
