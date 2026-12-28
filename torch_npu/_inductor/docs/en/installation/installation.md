# Installation Guide

## 2.1 Compatibility Notes

Currently, Inductor-Ascend does not yet provide a standalone software package. Instead, it is released together with the TorchNPU package as a subdirectory of TorchNPU (the same as the PyTorch community). Install the TorchNPU plugin first, and then install the Triton-Ascend dependencies according to the dependency installation instructions in section 2.2 before using Inductor-Ascend.
Follow the [Quick Installation Guide](../../../../../docs/en/installation_guide/quick_install.md) to install TorchNPU. Check the [version compatibility table](../../../../../COMPATIBILITY.en.md) to ensure that your CANN version matches your TorchNPU version.

### PyTorch Version Support

PyTorch 2.10.0 and PyTorch 2.13.0 are currently supported.

### Python Version Support

Inductor-Ascend supports use in a Python 3.14 environment, and no feature switch needs to be added or modified for this purpose. Python 3.14 requires a matching version that provides the cp314 installation package. The currently supported combinations are as follows:

| PyTorch Version | TorchNPU Installation Package Version | Triton-Ascend Version |
| --- | --- | --- |
| 2.13.0 | 2.13.0 | 3.6.0 |
| 2.10.0 | 2.10.0 | 3.6.0 |

When using other version combinations, first confirm that PyTorch, TorchNPU, Triton-Ascend, and other third-party dependencies all provide Python 3.14 installation packages and keep their versions matched.

Use the following commands to confirm the Python interpreter version, basic imports, and NPU backend registration:

```shell
python --version
python -c "import torch; import torch_npu; print(torch.__version__); print(torch.npu.is_available())"
```

After completing the preceding checks, use a minimal sample to confirm that torch.compile can correctly trigger NPU compilation and execution (the first execution triggers compilation and takes longer than subsequent executions):

```python
import torch
import torch_npu


@torch.compile
def fn(x):
    return torch.relu(torch.sin(x) + x)


x = torch.randn(1024, 1024, device="npu", dtype=torch.float16)
out = fn(x)
torch.npu.synchronize()
print(out.shape)
```

After `torch.npu.is_available()` returns `True` and the preceding sample outputs correctly, you can continue to verify with the quick start samples in each feature document. When using multi-process compilation, DataLoader, or custom workers, ensure that the objects and functions passed to subprocesses are serializable and avoid relying on local state that is valid only in the parent process.

## 2.2 Dependency Installation

### Triton-Ascend (TA) Dependencies

Inductor-Ascend generates, compiles, and executes Triton-Ascend operators. If you use the Inductor-Ascend backend, you must install Triton-Ascend (TA) first.

**Installation guide:** [Triton-Ascend Installation Guide](https://github.com/triton-lang/triton-ascend/blob/main/docs/en/installation_guide.md)

### CATLASS Dependencies

When using the CATLASS backend for CV fusion, install CATLASS.

**Installation guide:** [CATLASS Quick Start Guide](https://gitcode.com/cann/catlass/blob/master/docs/en/1_Practice/01_quick_start.md)
