# Inference Guide

This README describes how to run inference with the **DCNv2**, **DIN**, **MMOE**, and **ETA** models (including both eager and torch.compile modes). The results are output after the run completes.

---

## Table of Contents

- [1. Dataset Processing](#1-dataset-processing)
  - [1.1 DIN and DCNv2](#11-din-and-dcnv2)
  - [1.2 MMOE and ETA](#12-mmoe-and-eta)
- [2. Model Inference](#2-model-inference)
    - [2.1 eager mode (default)](#21-eager-mode-default)
    - [2.2 Enable torch.compile (optional)](#22-enable-torchcompile-optional)
    - [2.3 Collect profile files (optional)](#23-collect-profile-files-optional)

---

## 1. Dataset Processing

### 1.1 DIN and DCNv2

The inference dataset for **DIN** and **DCNv2** comes from sample data in the CTR_Algorithm repository and does not require manual download.

https://github.com/Prayforhanluo/CTR_Algorithm/tree/main/data

Run the following command in the DIN or DCNv2 directory:

```bash
git clone https://github.com/Prayforhanluo/CTR_Algorithm.git
```

- Dataset directory: `CTR_Algorithm/data/data.csv`

### 1.2 MMOE and ETA

Go to the **MMOE** or **ETA** folder and perform the following data preprocessing.

The inference dataset comes from the Ali-CPP dataset at https://tianchi.aliyun.com/dataset/408 and requires the following preprocessing:

1. Download the dataset and place it in the `alicpp` folder under the current directory.
2. For the subsequent steps, refer to: https://gitee.com/ascend/RecSDK/blob/develop_torch_benchmark/torch_examples_benchmark/model_zoo/README.md

After the execution completes, the dataset is generated to the `aliccp_out` directory by default.

Network dependencies are listed in `requirements.txt`. Install them directly:

```bash
pip install -r ./requirements.txt
```

When the model runs, the dataset path loaded by default is `./aliccp/aliccp_out/`. The model script also supports specifying the dataset directory dynamically at runtime with the following command:

```bash
python eta.py --data_dir path/to/your/data/
```

## 2. Model Inference

Go to the **DCNv2** folder and run the inference script `dcnv2.py` directly.

- Note: apply the patch file before running this network. The steps are as follows:

  ```bash
  cd DCNv2
  unix2dos dcnv2.patch        # run this on an ARM machine
  git apply dcnv2.patch
  ```

### 2.1 eager mode (default)

```bash
python dcnv2.py
```

### 2.2 Enable `torch.compile` (optional)

The script already supports a switch such as `--enable_compile`. Enable it as follows:

```bash
python dcnv2.py \
--enable_compile
```

### 2.3 Collect profile files (optional)

The script already supports a switch such as `--enable_profiler`. Enable it as follows:

```bash
python dcnv2.py \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 6 \
```

Use `--profiler_start_step` and `--profiler_end_step` to set the start and end steps of the profiler, respectively.
