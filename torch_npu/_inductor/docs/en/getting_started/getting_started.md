# Quick Start

## Introduction

Inductor, as the core backend option of the PyTorch compilation mode, can be called directly through torch.compile(backend="inductor").

**Prerequisites**:

- PyTorch 2.0+
- CANN 8.0+
- Ascend driver 23.0+

To use the Inductor backend of the PyTorch compilation mode on Ascend, follow these steps:

1. **Environment preparation**: Ensure that the Ascend driver, CANN, and the PyTorch version corresponding to TorchNPU are installed.
2. **Environment variable configuration**: Set the required Ascend driver and CANN environment variables.
3. **Verify the installation**: Run a simple test case to verify the environment configuration.
4. **Start using Inductor**: See the [torch.compile overview](../../../../../docs/en/user_guide/torch_compile/overview.md).
