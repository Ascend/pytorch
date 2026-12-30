# Baichuan2-7B-Chat Finetuning Training

This README describes how to use the **Baichuan2-7B-Chat** model weights with the `alpaca_zh_demo.json` sample data provided by **LlamaFactory** to complete data download, preprocessing, and training startup (including both eager and torch.compile modes).

---

## Table of Contents

- [1. Model Weights](#1-model-weights)
- [2. Data Acquisition](#2-data-acquisition)
- [3. Data Preprocessing](#3-data-preprocessing)
- [4. Model Training](#4-model-training)
  - [4.1 eager mode (default)](#41-eager-mode-default)
  - [4.2 Enable torch.compile (optional)](#42-enable-torchcompile-optional)

---

### Environment Setup

The dependencies for this project are listed in `requirements.txt`. Install them directly:

```bash
pip install -r ../utils/requirements.txt
```

## 1. Model Weights

- Hugging Face model: **baichuan-inc/Baichuan2-7B-Chat**  
  https://huggingface.co/baichuan-inc/Baichuan2-7B-Chat

- Download it with the following custom script:

```bash
python ../utils/download_hf.py --model baichuan-inc/Baichuan2-7B-Chat --save_path ./Baichuan2-7B-Chat
```

> [!WARNING]
> Baichuan2 depends on custom Python code in the model repository. The script does not run remote code by default; use `--trust-remote-code` only after confirming that the model source is trustworthy.
> When using a remote model repository, always specify the full 40-character commit hash with `--revision` to prevent the reviewed code from being replaced by later updates. Prefer a locally verified model directory.

## 2. Data Acquisition

The training dataset comes from sample data in the LlamaFactory repository:

- `alpaca_zh_demo.json`  
  https://github.com/hiyouga/LlamaFactory/blob/main/data/alpaca_zh_demo.json

It is recommended to download the raw file directly to local storage:

```bash
wget -O alpaca_zh_demo.json \
https://raw.githubusercontent.com/hiyouga/LlamaFactory/main/data/alpaca_zh_demo.json
```

## 3. Data Preprocessing

This project provides `preprocess.py` to convert the Alpaca format (`instruction`/`input`/`output`) into the `conversations` format commonly used by Baichuan.

### Command

```bash
python preprocess.py -i alpaca_zh_demo.json -o train.json
```

## 4. Model Training

Training script: `run_baichuan2.sh`. The script supports training on both GPU and NPU.

Before starting training, modify the path parameters in the script:

- Model weights path (local directory)
- Training data path (the preprocessed `train.json`)

### 4.1 eager mode (default)

```bash
bash run_baichuan2.sh
```

### 4.2 Enable `torch.compile` (optional)

Add the `--enable_compile` option to run in graph mode. When training on a GPU, the default backend is triton. When training on an NPU, specify the backend as mlir or dvm; mlir is used by default.

**Default backend (mlir; `--npu-backend` can be omitted):**

```bash
bash run_baichuan2.sh \
  --enable_compile
```

**Explicitly set the backend to mlir:**

```bash
bash run_baichuan2.sh \
  --enable_compile \
  --npu-backend mlir
```

**Switch the backend to dvm:**

```bash
bash run_baichuan2.sh \
  --enable_compile \
  --npu-backend dvm
```

When training on an NPU, use the `--mfusion` parameter to enable the MFusion graph-operator fusion optimization, which works with different NPU graph-mode backends to further improve model performance. The usage example is as follows:

```bash
bash run_baichuan2.sh \
  --enable_compile \
  --npu-backend dvm \
  --mfusion
```

### 4.3 Collect profile files (optional)

The script already supports a switch such as `--enable_profiler`. Enable it as follows:

```bash
bash run_baichuan2.sh \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 6 \
```

Use `--profiler_start_step` and `--profiler_end_step` to set the start and end steps of the profiler, respectively.
