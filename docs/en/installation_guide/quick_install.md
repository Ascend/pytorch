# Quick Installation

This document describes how to install and verify the PyTorch framework and the TorchNPU plugin, covering two installation methods, online installation (Pip) and offline installation (Whl), pre-installation preparation, and post-installation verification. It is intended for users who use PyTorch for training and inference on Ascend NPUs.

Before performing the installation, carefully read the [Pre-installation Preparation](#pre-installation-preparation) document and confirm that all installation prerequisites are met.

## Installing the PyTorch Framework and the TorchNPU Plugin

|PyTorch Version<!-- class: installation_torch_npu -->|TorchNPU Plugin Version|Python Version|System Architecture|CANN Version|Installation Method| Installation Command|
|--|--|--|--|--|--|--|
|2.16.0|master|Python 3.14|AArch64|9.3.0|Online installation (Pip)| <copy># Download and install the PyTorch framework<br>pip3 install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># Download and install the TorchNPU plugin<br>pip3 install torch-npu==2.16.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.16.0|master|Python 3.14|AArch64|9.3.0|Offline installation (Whl)| <copy># 1. Download the installation packages and dependencies in an online environment<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp314-cp314-manylinux_2_28_aarch64.whl" torch_npu==2.16.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2. Copy the package directory to the offline environment<br><br># 3. Install in the offline environment<br>pip3 install --no-index --find-links=./package torch==2.16.0+cpu numpy pyyaml ninja torch_npu==2.16.0rc1</copy> |
|2.16.0|master|Python 3.14|X86_64|9.3.0|Online installation (Pip)| <copy># Download and install the PyTorch framework<br>pip3 install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># Download and install the TorchNPU plugin<br>pip3 install torch-npu==2.16.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.16.0|master|Python 3.14|X86_64|9.3.0|Offline installation (Whl)| <copy># 1. Download the installation packages and dependencies in an online environment<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp314-cp314-manylinux_2_28_x86_64.whl" torch_npu==2.16.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2. Copy the package directory to the offline environment<br><br># 3. Install in the offline environment<br>pip3 install --no-index --find-links=./package torch==2.16.0+cpu numpy pyyaml ninja torch_npu==2.16.0rc1</copy> |
|2.16.0|master|Python 3.13|AArch64|9.3.0|Online installation (Pip)| <copy># Download and install the PyTorch framework<br>pip3 install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># Download and install the TorchNPU plugin<br>pip3 install torch-npu==2.16.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.16.0|master|Python 3.13|AArch64|9.3.0|Offline installation (Whl)| <copy># 1. Download the installation packages and dependencies in an online environment<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp313-cp313-manylinux_2_28_aarch64.whl" torch_npu==2.16.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2. Copy the package directory to the offline environment<br><br># 3. Install in the offline environment<br>pip3 install --no-index --find-links=./package torch==2.16.0+cpu numpy pyyaml ninja torch_npu==2.16.0rc1</copy> |
|2.16.0|master|Python 3.13|X86_64|9.3.0|Online installation (Pip)| <copy># Download and install the PyTorch framework<br>pip3 install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># Download and install the TorchNPU plugin<br>pip3 install torch-npu==2.16.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.16.0|master|Python 3.13|X86_64|9.3.0|Offline installation (Whl)| <copy># 1. Download the installation packages and dependencies in an online environment<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl" torch_npu==2.16.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2. Copy the package directory to the offline environment<br><br># 3. Install in the offline environment<br>pip3 install --no-index --find-links=./package torch==2.16.0+cpu numpy pyyaml ninja torch_npu==2.16.0rc1</copy> |
|2.16.0|master|Python 3.12|AArch64|9.3.0|Online installation (Pip)| <copy># Download and install the PyTorch framework<br>pip3 install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># Download and install the TorchNPU plugin<br>pip3 install torch-npu==2.16.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.16.0|master|Python 3.12|AArch64|9.3.0|Offline installation (Whl)| <copy># 1. Download the installation packages and dependencies in an online environment<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl" torch_npu==2.16.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2. Copy the package directory to the offline environment<br><br># 3. Install in the offline environment<br>pip3 install --no-index --find-links=./package torch==2.16.0+cpu numpy pyyaml ninja torch_npu==2.16.0rc1</copy> |
|2.16.0|master|Python 3.12|X86_64|9.3.0|Online installation (Pip)| <copy># Download and install the PyTorch framework<br>pip3 install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># Download and install the TorchNPU plugin<br>pip3 install torch-npu==2.16.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.16.0|master|Python 3.12|X86_64|9.3.0|Offline installation (Whl)| <copy># 1. Download the installation packages and dependencies in an online environment<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl" torch_npu==2.16.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2. Copy the package directory to the offline environment<br><br># 3. Install in the offline environment<br>pip3 install --no-index --find-links=./package torch==2.16.0+cpu numpy pyyaml ninja torch_npu==2.16.0rc1</copy> |
|2.16.0|master|Python 3.11|AArch64|9.3.0|Online installation (Pip)| <copy># Download and install the PyTorch framework<br>pip3 install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># Download and install the TorchNPU plugin<br>pip3 install torch-npu==2.16.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.16.0|master|Python 3.11|AArch64|9.3.0|Offline installation (Whl)| <copy># 1. Download the installation packages and dependencies in an online environment<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp311-cp311-manylinux_2_28_aarch64.whl" torch_npu==2.16.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2. Copy the package directory to the offline environment<br><br># 3. Install in the offline environment<br>pip3 install --no-index --find-links=./package torch==2.16.0+cpu numpy pyyaml ninja torch_npu==2.16.0rc1</copy> |
|2.16.0|master|Python 3.11|X86_64|9.3.0|Online installation (Pip)| <copy># Download and install the PyTorch framework<br>pip3 install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># Download and install the TorchNPU plugin<br>pip3 install torch-npu==2.16.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.16.0|master|Python 3.11|X86_64|9.3.0|Offline installation (Whl)| <copy># 1. Download the installation packages and dependencies in an online environment<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl" torch_npu==2.16.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2. Copy the package directory to the offline environment<br><br># 3. Install in the offline environment<br>pip3 install --no-index --find-links=./package torch==2.16.0+cpu numpy pyyaml ninja torch_npu==2.16.0rc1</copy> |

> [!NOTE]
>
> - The architecture and Python version of the online environment must be consistent with those of the offline environment.
> - If you need to download across platforms, pip allows you to add the parameters `--platform <target platform tag> --python-version <Python version> --only-binary=:all:`, for example:
>
>     ```bash
>     pip3 download --platform manylinux_2_28_aarch64 --python-version 3.14 --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./ torch_npu==2.16.0rc1
>     ```
>
>   `--platform` is not the kernel version and does not automatically include compatible tags for lower glibc versions. You can run `pip debug --verbose` in the offline environment to view all compatible tags. Based on the glibc, architecture, and Python version of the target platform, use the following script to download:
>
>     ```bash
>     pip3 download --python-version 3.14 --only-binary=:all: \
>       --platform manylinux_2_28_aarch64 \
>       --platform manylinux_2_27_aarch64 \
>       --platform manylinux2014_aarch64 \
>       --dest ./ numpy==2.3.5
>     ```
>
> - If an error such as "google or protobuf cannot be found, or the protobuf version is too high" occurs, run the following command in the package directory:
>
>     ```bash
>     pip3 install --no-index --find-links=./ protobuf==3.20
>     ```
>
> - For more PyTorch versions, see [Links for torch](https://download.pytorch.org/whl/torch/).
> - For more TorchNPU plugin versions, see [PyTorch Release](https://gitcode.com/Ascend/pytorch/releases).
> - The Triton-Ascend plugin is used to support the graph mode Inductor backend and only supports PyTorch 2.10.0 and 2.13.0.

## Pre-installation Preparation

### Hardware Compatibility

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 inference products</term>: Not Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2 inference products</term>: Not Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Supported
<!-- end id6 -->
<!-- npu="310p" id7 -->
- <term>Atlas inference products</term>: Not Supported
<!-- end id7 -->
<!-- npu="310b" id8 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not Supported
<!-- end id8 -->

### Environment Preparation

> [!NOTICE]
>
> You are advised to use a non-root user to install and run programs, and to properly manage the permissions of the directories and files where the installer is located: set folder permissions to 750 and file permissions to 640. You can control the permissions of installed files by setting umask, for example, setting umask to 0027. For more security-related content, see the "File Permission Control" description for each component in *[Security Statement](../reference/security_statement.md)*.

- Install the matching versions of the NPU driver and firmware and CANN software (Toolkit, ops, and NNAL), and configure CANN environment variables. For details, refer to *[CANN Quick Installation](https://www.hiascend.com/cann/download?versionId=830&ids=d806%2Ch0501%2Ch0601%2Ch0703&currentTab=0)*.

    CANN software provides a process-level environment variable setting script. Before using the NPU to execute service code in training or inference scenarios, you must call this script. Otherwise, the service code cannot be executed.

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh
    ```

    The preceding commands use the default path after installation by the root user as an example. Replace it with the actual path of set\_env.sh.

- Python 3.11 offers better scheduling (that is, dispatch) performance than Python 3.10. Python 3.11 or later is recommended.

## Post-Installation Verification

Run the following commands to check whether the PyTorch framework and the TorchNPU plugin are installed successfully.

```bash
python3 -c "import torch;import torch_npu; a = torch.randn(3, 4).npu(); print(a + a);"
```

Output similar to the following indicates a successful installation.

```text
tensor([[-0.6066,  6.3385,  0.0379,  3.3356],
        [ 2.9243,  3.3134, -1.5465,  0.1916],
        [-2.1807,  0.2008, -1.1431,  2.1523]], device='npu:0')
```

To view the versions of the installed Python, PyTorch, and TorchNPU in the current environment, see [Querying Versions](./references/check_installed_versions.md).

## Building from Source

For most users, it is recommended to directly use the precompiled Whl packages to install the PyTorch framework and the TorchNPU plugin, to simplify the installation process and obtain a more stable user experience. If you need to perform functional testing, customization, or custom builds, see [Building from Source](./building_from_source.md) to compile from the source code and obtain the required Whl packages.

## Installing Extension Modules

For most users, installing the PyTorch framework and the TorchNPU plugin meets basic training and inference requirements. However, in specific development scenarios, you may also need to install the corresponding extension modules. For example, if you need to develop using C++ interfaces, see [Building libtorch\_npu](./references/building_libtorch_npu.md). If you need to perform computer vision tasks, see [Installing torchvision](https://pytorch.org/get-started/locally/).
