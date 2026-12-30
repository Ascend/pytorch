# llama3&llama3.2 Finetuning Training

This README describes how to use the **llama3-8B & llama3.2-3B** model weights with the `c4_demo.jsonl` sample data provided by **LlamaFactory** to complete data download, preprocessing, and training startup (including both eager and torch.compile modes).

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

- ModelScope model: **llama3-8B**  
  https://modelscope.cn/models/LLM-Research/Meta-Llama-3-8B

- ModelScope model: **llama3.2-3B**  
  https://modelscope.cn/models/LLM-Research/Llama-3.2-3B

Download the model directly from the model files section on the linked page, or use the SDK download method officially recommended by ModelScope:

```bash
#llama3-8B
from modelscope import snapshot_download
model_dir = snapshot_download('LLM-Research/Meta-Llama-3-8B')


#llama3.2-3B
from modelscope import snapshot_download
model_dir = snapshot_download('LLM-Research/Llama-3.2-3B')
```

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

Data has already been preprocessed in `train_llama3.py`. This script supports pretraining of `llama3-8B` and `Llama-3.2-3B`. During training, modify the model weights path with `--model_path`.

## 4. Model Training

Training script: `run_llama3.sh`. The script supports training on both GPU and NPU.

Before starting training, modify the path parameters in the script:

- Model weights path
- Training data path

### 4.1 eager mode (default)

```bash
bash run_llama3.sh
```

### 4.2 Enable `torch.compile` (optional)

Add the `--enable_compile` option to run in graph mode. When training on a GPU, the default backend is triton. When training on an NPU, specify the backend as mlir or dvm; mlir is used by default.

**Default backend (mlir; `--npu-backend` can be omitted):**

```bash
bash run_llama3.sh \
  --enable_compile
```

**Explicitly set the backend to mlir:**

```bash
bash run_llama3.sh \
  --enable_compile \
  --npu-backend mlir
```

**Switch the backend to dvm:**

```bash
bash run_llama3.sh \
  --enable_compile \
  --npu-backend dvm
```

### 4.3 Collect profile files (optional)

The script already supports a switch such as `--enable_profiler`. Enable it as follows:

```bash
bash run_llama3.sh \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 6 \
```

Use `--profiler_start_step` and `--profiler_end_step` to set the start and end steps of the profiler, respectively.
