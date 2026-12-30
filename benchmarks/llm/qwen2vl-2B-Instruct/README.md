# qwen2vl-2B-Instruct Finetuning Training

This README describes how to use the **qwen2vl-2B-Instruct** model weights with the `cc12images` sample data provided by **pixparse/cc12m-wds** to complete data download, preprocessing, and training startup (including both eager and torch.compile modes).

---

## Table of Contents

- [1. Model Weights](#1-model-weights)
- [2. Data Acquisition and Preprocessing](#2-data-acquisition-and-preprocessing)
- [3. Model Training](#3-model-training)
  - [3.1 eager mode (default)](#31-eager-mode-default)
  - [3.2 Enable torch.compile (optional)](#32-enable-torchcompile-optional)
  - [3.3 Collect profile files (optional)](#33-collect-profile-files-optional)

---

## 1. Model Weights

- Hugging Face model: **mistralai/Mamba-Codestral-7B-v0.1**  
  https://huggingface.co/mistralai/Mamba-Codestral-7B-v0.1

- Download it with the following custom script:

```bash
python ../utils/download_hf.py --model Qwen/Qwen2-VL-2B-Instruct --save_path ./Qwen2-VL-2B-Instruct
```

### Environment Note

The dependencies for this project are listed in `requirements.txt`. Install them directly:

```bash
pip install -r ../utils/requirements.txt
```

## 2. Data Acquisition and Preprocessing

```bash
pip install -U huggingface_hub webdataset pillow
python build_dataset.py \
  --pattern "cc12m-train-0000.tar" \
  --out-json train_data_0.json \
  --img-dir ./cc12m_dataset
```

## 3. Model Training

Training script: `run_train.sh`

Before starting training, modify the path parameters in the script:

- Model weights path
- Training data path

### 3.1 eager mode (default)

```bash
bash run_train.sh
```

### 3.2 Enable `torch.compile` (optional)

Add the `--enable_compile` option to run in graph mode. When training on a GPU, the default backend is triton. When training on an NPU, specify the backend as mlir or dvm; mlir is used by default.

**Default backend (mlir; `--npu-backend` can be omitted):**

```bash
bash run_train.sh \
  --enable_compile
```

**Explicitly set the backend to mlir:**

```bash
bash run_train.sh \
  --enable_compile \
  --npu-backend mlir
```

**Switch the backend to dvm:**

```bash
bash run_train.sh \
  --enable_compile \
  --npu-backend dvm
```

When training on an NPU, use the `--mfusion` parameter to enable the MFusion graph-operator fusion optimization, which works with different NPU graph-mode backends to further improve model performance. The usage example is as follows:

```bash
bash run_train.sh \
  --enable_compile \
  --npu-backend dvm \
  --mfusion
```

### 3.3 Collect profile files (optional)

The script already supports a switch such as `--enable_profiler`. Enable it as follows:

```bash
bash run_train.sh \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 6 \
```

Use `--profiler_start_step` and `--profiler_end_step` to set the start and end steps of the profiler, respectively.
