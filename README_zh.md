# LSE-Codec

[English](README.md) | [简体中文](README_zh.md)

论文 **"LSE-Codec: An Arbitrary Frame-Rate Compliant Lossless Compression Model for Neuromorphic Spike Camera"**（*Data Compression Conference (DCC), 2026*）的官方 PyTorch 推理与编解码实现。

> **作者：** Fanke Dong, Yiyang Zhou, Chuanmin Jia  
> **论文链接：** [DCC 2026](https://ieeexplore.ieee.org/abstract/document/11510418) | **预训练权重：** [下载链接](https://pan.baidu.com/s/1T278Nt8vWgEeE1QMHfN5Sw?pwd=qmzs)  
> **开源说明：** 当前开放评测（`eval.py`）、独立编码（`encode.py`）与独立解码（`decode.py`）代码。

---

## 简介

神经形态脉冲相机（Neuromorphic Spike Camera）能够以极高的时间分辨率（每秒数万帧）连续输出异步二值脉冲流，但也带来了巨大的存储与传输开销。现有的学习型脉冲压缩方法通常在时间维度上聚合固定帧数的脉冲帧，难以灵活适配不同或任意变化的采样帧率。

**LSE-Codec** 直接针对单帧二值脉冲图 `(1, H, W)` 进行**支持任意帧率的严格无损压缩**，无需依赖固定时间窗口：

1. **空域位打包（`4 × 2` Bit-Packing）：** 对单帧二值脉冲图进行对称边界填充，并在空间维度上按 `4 × 2` 块打包为取值范围 `[0, 255]` 的 8-bit 离散符号图。
2. **超先验隐变量编码（`EnhancedPrior`）：** 采用带残差注意力与 GDN/IGDN 的分析-合成超先验网络提取紧凑空域先验特征（`y`, `z`），并通过 CompressAI（`GaussianConditional` 与 `EntropyBottleneck`）进行熵编码。
3. **四阶段空域自回归熵模型：** 将打包后的符号图按 `2 × 2` 网格划分为 4 个子图（`x1, x2, x3, x4`），利用多尺度膨胀卷积注意力模块（`AttnBlock`），在隐变量特征与已编码子图条件下自回归预测 256 维离散概率分布。
4. **严格无损算术编解码：** 使用 `torchac` 对离散符号执行算术编解码，并在解码端解包并中心裁剪回与输入完全一致的 `(H, W)` 二值脉冲帧。

```text
单帧二值脉冲 (1, H, W)
        │
        ▼  pack_bits (4x2)
8-bit 符号图 (1, H', W') ──► EnhancedPrior (y, z) ──► 隐变量上下文特征 u
        │                                                       │
        ▼  2x2 子图划分 (x1, x2, x3, x4)                        │
        └──────────────────► 四阶段 AttnBlock 自回归概率预测 ◄───┘
                                     │
                                     ▼  torchac 算术编码
                                 无损二进制码流
```

---

## 仓库目录结构

```text
LSE-Codec/
├── eval.py                   # 无损压缩评测脚本（支持基准数据集、目录及任意单个 .dat 文件）
├── encode.py                 # 独立编码脚本：二值脉冲 .dat -> 紧凑无损码流 .lse
├── decode.py                 # 独立解码脚本：紧凑无损码流 .lse -> 还原二值脉冲 .dat
├── requirements.txt          # Python 依赖清单
├── LICENSE                   # MIT 开源协议
├── README.md                 # 英文说明文档
├── README_zh.md              # 中文说明文档
├── model/
│   ├── __init__.py
│   ├── lse_codec.py          # 主模型 LSECodec（PFModel 别名）与 AttnBlock 定义
│   ├── lossy_model.py        # EnhancedPrior 超先验隐变量模块
│   ├── spkmodel.py           # Encoder / Decoder / HyperEncoder / HyperDecoder 主干网络
│   ├── entropy.py            # 256 维离散概率熵模型 DiscreteProbability_color (torchac)
│   ├── bitstream.py          # 紧凑二进制 .lse 码流读写器与权重加载工具
│   └── utils.py              # 自定义 lower_bound 算子
└── dataload/
    ├── __init__.py
    ├── dataset.py            # 基准测试集（avs/r1、pku_recon）、目录及单文件加载器
    └── preprocess.py         # .dat 脉冲文件读写与空域 pack_bits / unpack_bits
```

---

## 环境安装

建议使用 Python 3.8+ 并安装支持 CUDA 的 PyTorch（`torchac` 首次运行时需要借助 `ninja` 编译 C++/CUDA 扩展）。

```bash
conda create -n lse-codec python=3.8 -y
conda activate lse-codec

# 根据本机 CUDA 版本安装 PyTorch（以下以 CUDA 12.1 为例）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 安装其余依赖
pip install -r requirements.txt
```

> **提示：** 首次运行 `torchac` 时会自动通过 `ninja` 编译后端扩展，请确保环境中已安装 C++ 编译器（Linux 下为 `g++`，Windows 下为 MSVC Build Tools）与 `ninja`。

---

## 预训练权重

下载预训练权重并放置到 `./checkpoints/` 目录下（例如 `./checkpoints/lse_codec.model`）：

| 模型 | 下载方式 | 说明 |
| :--- | :--- | :--- |
| **LSE-Codec (`lse_codec.model`)** |  [百度网盘](https://pan.baidu.com/s/1T278Nt8vWgEeE1QMHfN5Sw?pwd=qmzs) | 完全兼容原有 `PFModel` 权重字典 |

---

## 数据格式说明

脉冲相机数据为逐位打包的原始二进制 `.dat` 文件存储（每帧占 `H × W / 8` 字节，默认分辨率 `250 × 400`）。**默认开启垂直翻转（`flipud=True`）**以补偿脉冲相机传感器的倒像（若你的 `.dat` 数据本身为正像、无需翻转，可在 `eval.py` / `encode.py` 中传入 `--no_flipud`）。代码支持以下几种输入方式：

- **任意单个 `.dat` 文件：** 通过 `--input /path/to/sample.dat` 直接指定。
- **内置基准测试集与自定义目录（`--data_dir` + `--dataset`）：**
  - `avs` / `r1`（`AVS Dataset`，20 条序列，`250×400`）：`<data_dir>/<序列名>.dat`
  - `pku_recon`（`PKU-Spike-Recon`，8 条序列，`250×400`）：`<data_dir>/<序列名>.dat`
  - `custom`：自动扫描 `<data_dir>` 下所有 `*.dat` 文件，并按 `--height` 与 `--width` 加载。

---

## 模型评测（`eval.py`）

支持对单个 `.dat` 文件、自定义文件夹或论文基准测试集进行真实无损编解码评测，默认逐帧验证重建是否严格无损，并输出码率（`bpp`）、压缩比（`CR`）与平均编解码耗时：

```bash
# 直接评测任意单个 .dat 脉冲文件
python eval.py \
    --pretrain ./checkpoints/lse_codec.model \
    --input /path/to/sample.dat \
    --height 250 \
    --width 400

# 评测 AVS Dataset 测试集（20 条序列，--dataset avs 与 --dataset r1 等价）
python eval.py \
    --pretrain ./checkpoints/lse_codec.model \
    --dataset avs \
    --data_dir /path/to/AVS_Dataset

# 评测 PKU-Spike-Recon 测试集（8 条序列）
python eval.py \
    --pretrain ./checkpoints/lse_codec.model \
    --dataset pku_recon \
    --data_dir /path/to/PKU-Spike-Recon

# 评测自定义目录下的全部 .dat 文件
python eval.py \
    --pretrain ./checkpoints/lse_codec.model \
    --dataset custom \
    --data_dir /path/to/custom_dat_dir \
    --height 250 \
    --width 400
```

**常用可选参数：**
- `--no_flipud`：读取 `.dat` 时关闭垂直翻转（**默认开启** `flipud=True`；适用于 `--input` 或 `--dataset custom`）。
- `--max_frames N`：每条序列仅评测前 `N` 帧（默认 `-1` 表示评测全部帧）。
- `--skip_verify`：跳过逐帧无损校验，仅统计码率与耗时。
- `--device cpu`：在无 GPU 环境下使用 CPU 运行。

---

## 独立编码与解码（`encode.py` / `decode.py`）

LSE-Codec 支持将任意单个 `.dat` 脉冲文件压缩为自包含的 `.lse` 二进制码流文件，并可独立解码还原为逐字节一致的 `.dat` 文件。

### 编码（`.dat` -> `.lse`）

```bash
python encode.py \
    --pretrain ./checkpoints/lse_codec.model \
    --input /path/to/sample.dat \
    --output ./sample.lse \
    --height 250 \
    --width 400
```

- 编码默认开启垂直翻转（`flipud=True`）；若输入的 `.dat` 文件无需垂直翻转，可加上 `--no_flipud`（该标志会自动写入 22 字节的 `.lse` 文件头中，解码时自动保持一致）。
- 可使用 `--max_frames N` 仅编码前 `N` 帧。

### 解码（`.lse` -> `.dat`）

```bash
python decode.py \
    --pretrain ./checkpoints/lse_codec.model \
    --input ./sample.lse \
    --output ./sample_recon.dat \
    --ref /path/to/sample.dat
```

- 图像分辨率（`height`, `width`）、总帧数以及 `flipud` 方向均自动从 22 字节的 `.lse` 文件头中解析，无需手动指定。
- 可选参数 `--ref /path/to/sample.dat` 用于校验解码生成的 `.dat` 文件与原始 `.dat` 文件是否**逐字节完全一致**。

---

## 基准测试结果

eval模式下参考无损压缩性能（单位：`bpp`，即每脉冲像素比特数，越低越好）：

| 数据集 | 序列数 | 分辨率 | 隐变量 bpp | 自回归 bpp | 总 bpp | 压缩比（CR） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PKU-Spike-Recon** | 8 | 250 × 400 | 0.0020 | 0.3664 | **0.3684** | **2.71×** |
| **AVS Dataset** | 20 | 250 × 400 | 0.0022 | 0.4519 | **0.4540** | **2.20×** |

---

## 引用

如果本仓库对您的研究有所帮助，欢迎引用我们的论文：

```bibtex
@inproceedings{dong2026lsecodec,
  title     = {LSE-Codec: An Arbitrary Frame-Rate Compliant Lossless Compression Model for Neuromorphic Spike Camera},
  author    = {Dong, Fanke and Zhou, Yiyang and Jia, Chuanmin},
  booktitle = {Data Compression Conference (DCC)},
  year      = {2026}
}
```

---

## 致谢

本项目基于 [CompressAI](https://github.com/InterDigitalInc/CompressAI) 与 [torchac](https://github.com/fab-jul/torchac) 开发，感谢相关作者的开源贡献。

---

## 开源协议

本项目代码遵循 [MIT 协议](LICENSE)开源。项目所依赖的第三方库（如 CompressAI、torchac 等）仍遵循其各自原有的开源协议。
