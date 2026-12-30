# SDXL Finetuning Training

This README describes how to use the **SD3** model weights to complete data download, preprocessing, and training startup (including both eager and torch.compile modes).

---

## Table of Contents

- [SDXL Finetuning Training](#sdxl-finetuning-training)
  - [Table of Contents](#table-of-contents)
  - [1. Model Weights](#1-model-weights)
    - [Environment Note](#environment-note)
  - [2. Data Acquisition](#2-data-acquisition)
  - [3. Model Training](#3-model-training)
    - [3.1 eager mode (default)](#31-eager-mode-default)
    - [3.2 Enable `torch.compile` (optional)](#32-enable-torchcompile-optional)

---

## 1. Model Weights

- Hugging Face model: **stabilityai/stable-diffusion-3-medium-diffusers**  
  https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers

- Download it with the following custom script:

```bash
python ../utils/download_hf.py --model stabilityai/stable-diffusion-3-medium-diffusers --save_path ./stable-diffusion-3-medium-diffusers
```

### Environment Note

The dependencies for this project are listed in `requirements.txt`. Install them directly:

```bash
pip install -r ../utils/requirements.txt
```

## 2. Data Acquisition

The training dataset link is as follows:

https://huggingface.co/datasets/AdamLucek/oldbookillustrations-small/tree/main/data

- Obtain it with the following command:

```bash
wget https://huggingface.co/datasets/AdamLucek/oldbookillustrations-small/resolve/main/data/train-00000-of-00001.parquet
```

## 3. Model Training

Training script: `run_sd3.sh`. The script supports training on both GPU and NPU.

Before starting training, modify the path parameters in the script:

- Model weights path
- Training data path

### 3.1 eager mode (default)

```bash
bash run_sd3.sh
```

### 3.2 Enable `torch.compile` (optional)

Add the `--enable_compile` option to run in graph mode. When training on a GPU, the default backend is triton. When training on an NPU, specify the backend as mlir or dvm; mlir is used by default.

**Default backend (mlir; `--npu-backend` can be omitted):**

```bash
bash run_sd3.sh \
  --enable_compile
```

**Explicitly set the backend to mlir:**

```bash
bash run_sd3.sh \
  --enable_compile \
  --npu-backend mlir
```

**Switch the backend to dvm:**

```bash
bash run_sd3.sh \
  --enable_compile \
  --npu-backend dvm
```

When training on an NPU, use the `--mfusion` parameter to enable the MFusion graph-operator fusion optimization, which works with different NPU graph-mode backends to further improve model performance. The usage example is as follows:

```bash
bash run_sd3.sh \
  --enable_compile \
  --npu-backend dvm \
  --mfusion
```

### 3.3 Collect profile files (optional)

The script already supports a switch such as `--enable_profiler`. Enable it as follows:

```bash
bash run_sd3.sh \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 6 \
```

Use `--profiler_start_step` and `--profiler_end_step` to set the start and end steps of the profiler, respectively.
