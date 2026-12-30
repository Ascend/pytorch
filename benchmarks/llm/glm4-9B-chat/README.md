# glm4-9B-chat Finetuning Training

This README describes how to use the **glm4-9B-chat** model weights with the `c4_demo.jsonl` sample data provided by **LlamaFactory** to complete data download, preprocessing, and training startup (including both eager and torch.compile modes).

---

## Table of Contents

- [1. Model Weights](#1-model-weights)
- [2. Data Acquisition](#2-data-acquisition)
- [3. Data Preprocessing](#3-data-preprocessing)
- [4. Model Training](#4-model-training)
  - [4.1 eager mode (default)](#41-eager-mode-default)
  - [4.2 Enable torch.compile (optional)](#42-enable-torchcompile-optional)
  - [4.3 Collect profile files (optional)](#43-collect-profile-files-optional)

---

## 1. Model Weights

- Hugging Face model: **glm4-9B-chat**  
  https://huggingface.co/zai-org/glm-4-9b-chat

Download it directly from the `Files and versions` section on the linked page.

> [!NOTE]
> This script uses the built-in GLM4 implementation in Transformers and does not run custom Python code from the model repository. Use a native GLM4 model compatible with `transformers==4.57.1`.

### Environment Note

The dependencies for this project are listed in `requirements.txt`. Install them directly:

```bash
pip install -r ../utils/requirements.txt
```

## 2. Data Acquisition

The training dataset comes from sample data in the LlamaFactory repository and can be obtained directly from the following link:

- `c4_demo.json`  
  https://github.com/hiyouga/LlamaFactory/blob/main/data/c4_demo.jsonl

Or download the raw file directly to local storage:

```bash
wget -O c4_demo.json \
https://github.com/hiyouga/LlamaFactory/blob/main/data/c4_demo.jsonl
```

## 3. Data Preprocessing

Data has already been preprocessed in `train_glm4_9B.py`.

## 4. Model Training

Training script: `train_glm4_9B.sh`. The script supports training on both GPU and NPU.

Before starting training, modify the path parameters in the script:

- Model weights path (local directory)
- Training data path (the local `c4_demo.json`)

### 4.1 eager mode (default)

```bash
bash train_glm4_9B.sh
```

### 4.2 Enable `torch.compile` (optional)

Add the `--enable_compile` option to run in graph mode. When training on a GPU, the default backend is triton. When training on an NPU, specify the backend as mlir or dvm; mlir is used by default.

**Default backend (mlir; `--npu-backend` can be omitted):**

```bash
bash train_glm4_9B.sh \
  --enable_compile
```

**Explicitly set the backend to mlir:**

```bash
bash train_glm4_9B.sh \
  --enable_compile \
  --npu-backend mlir
```

**Switch the backend to dvm:**

```bash
bash train_glm4_9B.sh \
  --enable_compile \
  --npu-backend dvm
```

### 4.3 Collect profile files (optional)

The script already supports a switch such as `--enable_profiler`. Enable it as follows:

```bash
bash train_glm4_9B.sh \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 6 \
```

Use `--profiler_start_step` and `--profiler_end_step` to set the start and end steps of the profiler, respectively.
