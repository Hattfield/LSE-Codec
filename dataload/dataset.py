import os
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.utils.data as data

from .preprocess import get_spike_dat


AVS_SEQUENCES = [
    "Balloon",
    "Opera",
    "Clock2",
    "HighSpeedRail",
    "Numbers_on_car",
    "Bananas1",
    "BadmintonHitNet4",
    "Basketball2",
    "FlyingPoker3",
    "FlyingPokerPingpong",
    "FlyingRotation",
    "Football1",
    "Keyboard2",
    "ClockCup",
    "Mouse1",
    "PingpongServe",
    "Tennisball2",
    "Fruits1",
    "PKURotation",
    "HandMoving",
]

PKU_RECON_SEQUENCES = [
    "flower",
    "gallery",
    "lake",
    "office",
    "car",
    "train",
    "rotation1",
    "rotation2",
]


class SpikeTestDataset(data.Dataset):
    """Evaluation dataset for binary ``.dat`` spike camera sequences."""

    def __init__(
        self,
        root_dir: str,
        names: Optional[List[str]] = None,
        sub_dir: str = "",
        height: int = 250,
        width: int = 400,
        frame_num: int = -1,
        flipud: bool = True,
        dataset_name: str = "custom",
    ):
        self.root_dir = root_dir
        self.height = height
        self.width = width
        self.frame_num = frame_num
        self.flipud = flipud

        base_dir = os.path.join(root_dir, sub_dir) if sub_dir else root_dir
        if os.path.isfile(base_dir):
            self.data_list = [base_dir]
        elif names is not None:
            self.data_list = [os.path.join(base_dir, f"{name}.dat") for name in names]
        else:
            if not os.path.isdir(base_dir):
                raise FileNotFoundError(f"Dataset path not found: {base_dir}")
            self.data_list = sorted(
                os.path.join(base_dir, fname)
                for fname in os.listdir(base_dir)
                if fname.endswith(".dat")
            )

        print(f"Loaded {len(self.data_list)} '{dataset_name}' test sequence(s) from {base_dir}")

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, str]:
        frame_path = self.data_list[index]
        frames = get_spike_dat(
            frame_path,
            frame_num=self.frame_num,
            height=self.height,
            width=self.width,
            flipud=self.flipud,
        )
        return torch.from_numpy(frames.astype(np.uint8)).float(), frame_path


class AVSSpikeDataset(SpikeTestDataset):
    """Benchmark test dataset: AVS Dataset / r1 (20 spike sequences, 250x400)."""

    def __init__(self, root_dir: str, frame_num: int = -1):
        super().__init__(
            root_dir=root_dir,
            names=AVS_SEQUENCES,
            height=250,
            width=400,
            frame_num=frame_num,
            dataset_name="AVS Dataset (r1)",
        )


class PKUSpikeReconDataset(SpikeTestDataset):
    """Benchmark test dataset: PKU-Spike-Recon (8 spike sequences, 250x400)."""

    def __init__(self, root_dir: str, frame_num: int = -1):
        super().__init__(
            root_dir=root_dir,
            names=PKU_RECON_SEQUENCES,
            height=250,
            width=400,
            frame_num=frame_num,
            dataset_name="PKU-Spike-Recon",
        )


def build_test_dataset(
    dataset_name: str,
    root_dir: str,
    height: int = 250,
    width: int = 400,
    frame_num: int = -1,
    flipud: bool = True,
) -> SpikeTestDataset:
    """Factory function to construct one of the benchmark, folder, or single-file test datasets."""
    if os.path.isfile(root_dir):
        return SpikeTestDataset(
            root_dir=root_dir,
            height=height,
            width=width,
            frame_num=frame_num,
            flipud=flipud,
            dataset_name="single_file",
        )
    key = dataset_name.lower()
    if key in ("avs", "r1"):
        return AVSSpikeDataset(root_dir=root_dir, frame_num=frame_num)
    if key in ("pku_recon", "pku-spike-recon", "recon"):
        return PKUSpikeReconDataset(root_dir=root_dir, frame_num=frame_num)
    if key == "custom":
        return SpikeTestDataset(
            root_dir=root_dir,
            height=height,
            width=width,
            frame_num=frame_num,
            flipud=flipud,
            dataset_name="custom",
        )
    raise ValueError(
        f"Unsupported dataset '{dataset_name}'. Choose from: avs, r1, pku_recon, custom."
    )


# Backward-compatible aliases
R1_SEQUENCES = AVS_SEQUENCES
R1SpikeDataset = AVSSpikeDataset
r1_spike_one = AVSSpikeDataset
PKU_Spike_Recon_one = PKUSpikeReconDataset
