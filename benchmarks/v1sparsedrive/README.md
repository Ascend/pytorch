# SimpleV1SparseDrive (torch-npu / Ascend)

---

## 1. Project Overview

This project implements a model architecture named **SimpleV1SparseDrive**, which consists of the following modules:

| Module | Description |
|------|------|
| `data_preprocessor` | `BaseDataPreprocessor()` |
| `img_backbone` | ResNet (with a large number of `BatchNorm2d` layers) |
| `img_neck` | FPN |
| `head` | `V1SparseDriveHead` |
| ├─ `det_head` | Sparse4DHeadLike (with DeformableFeatureAggregation / FlashAttention / Refinement) |
| ├─ `map_head` | Sparse4DHeadLike |
| └─ `motion_plan_head` | Motion & Planning (with multi-layer FlashAttention / FFN / refinement) |
| `depth_branch` | DenseDepthNetLike (3 depth layers) |
| `grid_mask` | GridMask |

---

## 2. Environment and Dependencies

### 2.1 Hardware/System Requirements

- The Ascend NPU environment is installed correctly (driver / CANN, and so on)

### 2.2 Pip Environment Packages (verified reproducible)

- Basic dependency packages

```bash
pip install -r requirement.txt
```

- Install mmcv from source

```bash
git clone -b 1.x https://github.com/open-mmlab/mmcv.git
cd mmcv
MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py install
cd ..
```

> It is recommended to pin the versions above to keep the results reproducible.

---

## 3. Run Training and Validation

This project provides two run modes:

- **Eager (default)**: `torch.compile` is not enabled, and execution runs directly in dynamic-graph mode.
- **Graph/Compile**: enable `torch.compile` (Inductor graph mode) with `--compile`. The first step usually includes compilation overhead.

> Run **200 steps** by default (to change the number of steps, follow the parameters/configuration in `config.py` in this project).

### 3.1 Training (generate logs)

#### 3.1.1 Eager mode (default)

```bash
python train.py 2>&1 | tee eager.log
```

#### 3.1.2 Graph / torch.compile mode

```bash
python train.py --npu-backend dvm --compile 2>&1 | tee compile.log
```
