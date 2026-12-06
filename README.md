# LSE-Codec

[English](README.md) | [简体中文](README_zh.md)

Official PyTorch inference and codec implementation of **"LSE-Codec: An Arbitrary Frame-Rate Compliant Lossless Compression Model for Neuromorphic Spike Camera"** (*Data Compression Conference (DCC), 2026*).

> **Authors:** Fanke Dong, Yiyang Zhou, Chuanmin Jia  
> **Paper:** [DCC 2026](https://ieeexplore.ieee.org/abstract/document/11510418) | **Pretrained Weights:** [Download](https://pan.baidu.com/s/1T278Nt8vWgEeE1QMHfN5Sw?pwd=qmzs)  
> **Release Note:** This repository releases the evaluation (`eval.py`), standalone encoding (`encode.py`), and standalone decoding (`decode.py`) code.

---

## Overview

Neuromorphic spike cameras continuously fire asynchronous binary spikes at ultra-high temporal resolution (tens of thousands of frames per second), producing substantial storage and transmission overhead. Existing learned spike codecs typically aggregate a fixed number of consecutive spike frames along the temporal axis, limiting their flexibility under varying or arbitrary sampling frame rates.

**LSE-Codec** performs **single-frame, arbitrary frame-rate compliant lossless compression** directly on individual binary spike frames `(1, H, W)` without relying on fixed temporal windowing:

1. **Spatial Bit-Packing (`4 × 2`):** Each single binary spike frame is symmetrically padded and packed along the spatial domain (`4 × 2` binary blocks) into an 8-bit discrete symbol map (`[0, 255]`).
2. **Hyperprior Latent Coding (`EnhancedPrior`):** An analysis-synthesis hyperprior network with residual attention and GDN/IGDN transforms extracts compact spatial priors (`y`, `z`) entropy-coded via CompressAI (`GaussianConditional` and `EntropyBottleneck`).
3. **Four-Stage Spatial Autoregressive Entropy Model:** The packed symbol map is partitioned into 4 spatial sub-grids (`x1, x2, x3, x4`). Multi-scale dilated-attention blocks (`AttnBlock`) autoregressively predict 256-way discrete categorical probability distributions conditioned on the decoded latent feature and previously coded sub-grids.
4. **Bit-Exact Arithmetic Coding:** Discrete symbols are losslessly encoded/decoded with `torchac` and unpacked back to the exact original `(H, W)` binary spike frame.

```text
Binary Spike Frame (1, H, W)
        │
        ▼  pack_bits (4x2)
8-bit Symbol Map (1, H', W') ──► EnhancedPrior (y, z) ──► Latent Context u
        │                                                       │
        ▼  2x2 Sub-Grid Split (x1, x2, x3, x4)                  │
        └──────────────────► 4-Stage AttnBlock AR PMF ◄─────────┘
                                     │
                                     ▼  torchac Arithmetic Coding
                             Lossless Bitstream
```

---

## Repository Structure

```text
LSE-Codec/
├── eval.py                   # Lossless evaluation on benchmarks, folders, or a single .dat file
├── encode.py                 # Standalone encoder: binary spike .dat -> compressed .lse bitstream
├── decode.py                 # Standalone decoder: compressed .lse bitstream -> reconstructed .dat
├── requirements.txt          # Python dependencies
├── LICENSE                   # MIT License
├── README.md                 # English documentation
├── README_zh.md              # Chinese documentation
├── model/
│   ├── __init__.py
│   ├── lse_codec.py          # Main LSECodec (PFModel) & AttnBlock definitions
│   ├── lossy_model.py        # EnhancedPrior hyperprior latent module
│   ├── spkmodel.py           # Encoder, Decoder, HyperEncoder, HyperDecoder backbones
│   ├── entropy.py            # 256-way DiscreteProbability_color (torchac)
│   ├── bitstream.py          # Compact binary .lse bitstream writer/reader & checkpoint loader
│   └── utils.py              # Custom lower_bound operator
└── dataload/
    ├── __init__.py
    ├── dataset.py            # Benchmark presets (avs/r1, pku_recon), folder & single-file loaders
    └── preprocess.py         # .dat spike I/O and spatial pack_bits / unpack_bits
```

---

## Installation

We recommend Python 3.8+ with a CUDA-enabled PyTorch installation (required by `torchac` C++/CUDA extension compilation via `ninja`).

```bash
conda create -n lse-codec python=3.8 -y
conda activate lse-codec

# Install PyTorch matching your CUDA toolkit (example for CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt
```

> **Note:** On first run, `torchac` compiles its backend extension using `ninja`. Ensure a C++ compiler (`g++` on Linux or MSVC Build Tools on Windows) and `ninja` are available in your environment.

---

## Pretrained Models

Download the pretrained LSE-Codec weights and place the `.model` file under `./checkpoints/` (e.g., `./checkpoints/lse_codec.model`):

| Model | Download | Notes |
| :--- | :--- | :--- |
| **LSE-Codec (`lse_codec.model`)** | [Baidu Netdisk](https://pan.baidu.com/s/1T278Nt8vWgEeE1QMHfN5Sw?pwd=qmzs) | Compatible with `LSECodec` / `PFModel` state dicts |

---

## Data Format

Spike camera sequences are stored as raw bit-packed binary `.dat` files (`H × W / 8` bytes per frame, default `250 × 400`). **By default, vertical flip (`flipud=True`) is enabled** when reading and writing `.dat` files to compensate for spike camera sensor inversion (pass `--no_flipud` if your `.dat` data does not require flipping). Supported inputs include:

- **Single `.dat` file:** Any standalone `.dat` file passed via `--input /path/to/sample.dat`.
- **Benchmark presets (`--data_dir` + `--dataset`):**
  - `avs` / `r1` (`AVS Dataset`, 20 sequences, `250×400`): `<data_dir>/<SequenceName>.dat`
  - `pku_recon` (`PKU-Spike-Recon`, 8 sequences, `250×400`): `<data_dir>/<SequenceName>.dat`
  - `custom`: Automatically discovers and evaluates all `*.dat` files in `<data_dir>` with user-specified `--height` and `--width`.

---

## Evaluation

Run true lossless encoding, decoding, and bit-exact verification on a benchmark dataset, custom folder, or any single `.dat` file:

```bash
# Evaluate directly on any single .dat spike file
python eval.py \
    --pretrain ./checkpoints/lse_codec.model \
    --input /path/to/sample.dat \
    --height 250 \
    --width 400

# Evaluate on AVS Dataset (20 sequences; --dataset avs or --dataset r1)
python eval.py \
    --pretrain ./checkpoints/lse_codec.model \
    --dataset avs \
    --data_dir /path/to/AVS_Dataset

# Evaluate on PKU-Spike-Recon (8 sequences)
python eval.py \
    --pretrain ./checkpoints/lse_codec.model \
    --dataset pku_recon \
    --data_dir /path/to/PKU-Spike-Recon

# Evaluate on a custom folder of .dat files
python eval.py \
    --pretrain ./checkpoints/lse_codec.model \
    --dataset custom \
    --data_dir /path/to/custom_dat_dir \
    --height 250 \
    --width 400
```

**Useful options:**
- `--no_flipud`: Disable vertical flip when loading `.dat` files (**enabled by default**, `flipud=True`; applies to `--input` or `--dataset custom`).
- `--max_frames N`: Evaluate only the first `N` frames per sequence (`-1` evaluates all frames).
- `--skip_verify`: Skip bit-exact lossless check to measure bitrate and speed only.
- `--device cpu`: Run on CPU if CUDA is unavailable.

---

## Standalone Encoding & Decoding

LSE-Codec supports compressing any standalone `.dat` spike file into a self-contained binary `.lse` bitstream and decoding it back to a byte-identical `.dat` file.

### Encode (`.dat` -> `.lse`)

```bash
python encode.py \
    --pretrain ./checkpoints/lse_codec.model \
    --input /path/to/sample.dat \
    --output ./sample.lse \
    --height 250 \
    --width 400
```

- Vertical flip (`flipud=True`) is **enabled by default**; pass `--no_flipud` if your `.dat` file does not require vertical flipping (the flag is recorded in the 22-byte `.lse` header automatically).
- Use `--max_frames N` to encode only the first `N` frames.

### Decode (`.lse` -> `.dat`)

```bash
python decode.py \
    --pretrain ./checkpoints/lse_codec.model \
    --input ./sample.lse \
    --output ./sample_recon.dat \
    --ref /path/to/sample.dat
```

- Frame resolution (`height`, `width`), frame count, and `flipud` orientation are read automatically from the 22-byte `.lse` header.
- Passing `--ref /path/to/sample.dat` is optional and verifies **byte-for-byte** lossless equivalence between the decoded `.dat` file and the original input.

---

## Benchmark Results

Reference lossless compression results in `eval` mode (bits per spike pixel, lower is better):

| Dataset | Sequences | Resolution | Latent bpp | AR bpp | Total bpp | Compression Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PKU-Spike-Recon** | 8 | 250 × 400 | 0.0020 | 0.3664 | **0.3684** | **2.71×** |
| **AVS Dataset** | 20 | 250 × 400 | 0.0022 | 0.4519 | **0.4540** | **2.20×** |

---

## Citation

If you find this repository useful for your research, please consider citing our paper:

```bibtex
@inproceedings{dong2026lsecodec,
  title     = {LSE-Codec: An Arbitrary Frame-Rate Compliant Lossless Compression Model for Neuromorphic Spike Camera},
  author    = {Dong, Fanke and Zhou, Yiyang and Jia, Chuanmin},
  booktitle = {Data Compression Conference (DCC)},
  year      = {2026}
}
```

---

## Acknowledgements

This codebase builds upon [CompressAI](https://github.com/InterDigitalInc/CompressAI) and [torchac](https://github.com/fab-jul/torchac). We thank the authors for making their work publicly available.

---

## License

This project is released under the [MIT License](LICENSE). Third-party dependencies (including CompressAI and torchac) remain subject to their respective licenses.
