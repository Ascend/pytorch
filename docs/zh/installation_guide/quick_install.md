# 快速安装

本文档介绍PyTorch框架和TorchNPU插件的安装与验证方法，涵盖在线安装（Pip）与离线安装（Whl）两种安装方式、安装前准备和安装后验证，适用于在昇腾NPU上使用PyTorch开展训练与推理的用户。

请在执行安装操作前，仔细阅读[安装前准备](#安装前准备)文档，并确认已满足所有安装前置要求。

## 安装PyTorch框架和TorchNPU插件

|PyTorch版本<!-- class: installation_torch_npu -->|TorchNPU插件版本|Python版本|系统架构|CANN版本|安装方式| 安装命令|
|--|--|--|--|--|--|--|
|2.15.0|master|Python 3.14|AArch64|9.2.2|在线安装（Pip）| <copy># 下载并安装PyTorch框架<br>pip3 install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># 下载并安装TorchNPU插件<br>pip3 install torch-npu==2.15.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.15.0|master|Python 3.14|AArch64|9.2.2|离线安装（Whl）| <copy># 1.在联网环境中下载安装包及依赖<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp314-cp314-manylinux_2_28_aarch64.whl" torch_npu==2.15.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2.将package目录拷贝至离线环境<br><br># 3.在离线环境中安装<br>pip3 install --no-index --find-links=./package torch==2.15.0+cpu numpy pyyaml ninja torch_npu==2.15.0rc1</copy>                                                                                                                                                                                                                                                      |
|2.15.0|master|Python 3.14|X86_64|9.2.2|在线安装（Pip）| <copy># 下载并安装PyTorch框架<br>pip3 install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># 下载并安装TorchNPU插件<br>pip3 install torch-npu==2.15.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.15.0|master|Python 3.14|X86_64|9.2.2|离线安装（Whl）| <copy># 1.在联网环境中下载安装包及依赖<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp314-cp314-manylinux_2_28_x86_64.whl" torch_npu==2.15.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2.将package目录拷贝至离线环境<br><br># 3.在离线环境中安装<br>pip3 install --no-index --find-links=./package torch==2.15.0+cpu numpy pyyaml ninja torch_npu==2.15.0rc1</copy>                                                                                                                                                                                                                                                          |
|2.15.0|master|Python 3.13|AArch64|9.2.2|在线安装（Pip）| <copy># 下载并安装PyTorch框架<br>pip3 install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># 下载并安装TorchNPU插件<br>pip3 install torch-npu==2.15.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.15.0|master|Python 3.13|AArch64|9.2.2|离线安装（Whl）| <copy># 1.在联网环境中下载安装包及依赖<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp313-cp313-manylinux_2_28_aarch64.whl" torch_npu==2.15.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2.将package目录拷贝至离线环境<br><br># 3.在离线环境中安装<br>pip3 install --no-index --find-links=./package torch==2.15.0+cpu numpy pyyaml ninja torch_npu==2.15.0rc1</copy>                                                                                                                                                                                                                                                      |
|2.15.0|master|Python 3.13|X86_64|9.2.2|在线安装（Pip）| <copy># 下载并安装PyTorch框架<br>pip3 install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># 下载并安装TorchNPU插件<br>pip3 install torch-npu==2.15.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.15.0|master|Python 3.13|X86_64|9.2.2|离线安装（Whl）| <copy># 1.在联网环境中下载安装包及依赖<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl" torch_npu==2.15.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2.将package目录拷贝至离线环境<br><br># 3.在离线环境中安装<br>pip3 install --no-index --find-links=./package torch==2.15.0+cpu numpy pyyaml ninja torch_npu==2.15.0rc1</copy>                                                                                                                                                                                                                                                          |
|2.15.0|master|Python 3.12|AArch64|9.2.2|在线安装（Pip）| <copy># 下载并安装PyTorch框架<br>pip3 install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># 下载并安装TorchNPU插件<br>pip3 install torch-npu==2.15.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.15.0|master|Python 3.12|AArch64|9.2.2|离线安装（Whl）| <copy># 1.在联网环境中下载安装包及依赖<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl" torch_npu==2.15.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2.将package目录拷贝至离线环境<br><br># 3.在离线环境中安装<br>pip3 install --no-index --find-links=./package torch==2.15.0+cpu numpy pyyaml ninja torch_npu==2.15.0rc1</copy>                                                                                                                                                                                                                                                         |
|2.15.0|master|Python 3.12|X86_64|9.2.2|在线安装（Pip）| <copy># 下载并安装PyTorch框架<br>pip3 install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># 下载并安装TorchNPU插件<br>pip3 install torch-npu==2.15.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.15.0|master|Python 3.12|X86_64|9.2.2|离线安装（Whl）| <copy># 1.在联网环境中下载安装包及依赖<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl" torch_npu==2.15.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2.将package目录拷贝至离线环境<br><br># 3.在离线环境中安装<br>pip3 install --no-index --find-links=./package torch==2.15.0+cpu numpy pyyaml ninja torch_npu==2.15.0rc1</copy>                                                                                                                                                                                                                                                          |
|2.15.0|master|Python 3.11|AArch64|9.2.2|在线安装（Pip）| <copy># 下载并安装PyTorch框架<br>pip3 install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># 下载并安装TorchNPU插件<br>pip3 install torch-npu==2.15.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.15.0|master|Python 3.11|AArch64|9.2.2|离线安装（Whl）| <copy># 1.在联网环境中下载安装包及依赖<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp311-cp311-manylinux_2_28_aarch64.whl" torch_npu==2.15.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2.将package目录拷贝至离线环境<br><br># 3.在离线环境中安装<br>pip3 install --no-index --find-links=./package torch==2.15.0+cpu numpy pyyaml ninja torch_npu==2.15.0rc1</copy>                                                                                                                                                                                                                                                      |
|2.15.0|master|Python 3.11|X86_64|9.2.2|在线安装（Pip）| <copy># 下载并安装PyTorch框架<br>pip3 install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu<br><br># 下载并安装TorchNPU插件<br>pip3 install torch-npu==2.15.0rc1 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/</copy> |
|2.15.0|master|Python 3.11|X86_64|9.2.2|离线安装（Whl）| <copy># 1.在联网环境中下载安装包及依赖<br>pip3 download --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./package "https://download.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl" torch_npu==2.15.0rc1 numpy pyyaml ninja protobuf==3.20<br><br># 2.将package目录拷贝至离线环境<br><br># 3.在离线环境中安装<br>pip3 install --no-index --find-links=./package torch==2.15.0+cpu numpy pyyaml ninja torch_npu==2.15.0rc1</copy>                                                                                                                                                                                                                                                          |

> [!NOTE]
>
> - 联网环境要求与离线环境系统架构、Python版本一致。
> - 若需要跨平台下载，pip可添加参数`--platform <目标平台标签> --python-version <Python版本> --only-binary=:all:`，比如：
>
>     ```bash
>     pip3 download --platform manylinux_2_28_aarch64 --python-version 3.14 --only-binary=:all: --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ --dest ./ torch_npu==2.15.0rc1
>     ```
>
>   `--platform`不是内核版本，不会自动包含低版本glibc的兼容标签。可在离线环境通过`pip debug --verbose`查看所有兼容标签，根据目标平台的glibc、架构及Python版本，通过以下脚本下载：
>
>     ```bash
>     pip3 download --python-version 3.14 --only-binary=:all: \
>       --platform manylinux_2_28_aarch64 \
>       --platform manylinux_2_27_aarch64 \
>       --platform manylinux2014_aarch64 \
>       --dest ./ numpy==2.3.5
>     ```
>
> - 出现“找不到google或protobuf，或者protobuf版本过高”报错时，需在package目录中执行如下命令：
>
>     ```bash
>     pip3 install --no-index --find-links=./ protobuf==3.20
>     ```
>
> - 更多PyTorch版本请参考[Links for torch](https://download.pytorch.org/whl/torch/)。
> - 更多TorchNPU插件版本请参考[PyTorch Release](https://gitcode.com/Ascend/pytorch/releases)。
> - Triton-Ascend插件用于支持图模式Inductor后端，且仅支持PyTorch 2.10.0和2.13.0版本。

## 安装前准备

### 硬件配套

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3推理系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id6 -->
<!-- npu="310p" id7 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id7 -->
<!-- npu="310b" id8 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id8 -->

### 环境准备

> [!NOTICE]
>
> 安装运行程序建议使用非root用户，且建议对安装程序的目录文件做好权限管控：文件夹权限设置为750，文件权限设置为640。可以通过设置umask控制安装后文件的权限，如设置umask为0027。更多安全相关内容请参见《[安全声明](../reference/security_statement.md)》中各组件关于“文件权限控制”的说明。

- 安装配套版本的NPU驱动固件、CANN软件（Toolkit、ops和NNAL）并配置CANN环境变量，具体请参考《[CANN 快速安装](https://www.hiascend.com/cann/download?versionId=830&ids=d806%2Ch0501%2Ch0601%2Ch0703&currentTab=0)》。

    CANN软件提供进程级环境变量设置脚本，训练或推理场景下使用NPU执行业务代码前需要调用该脚本，否则业务代码将无法执行。

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh
    ```

    以上命令以root用户安装后的默认路径为例，请用户根据set\_env.sh的实际路径进行替换。

- Python 3.11的调度（即下发）性能优于Python 3.10，建议用Python 3.11及以上。

## 安装后验证

执行以下命令可检查PyTorch框架和TorchNPU插件是否已成功安装。

```bash
python3 -c "import torch;import torch_npu; a = torch.randn(3, 4).npu(); print(a + a);"
```

输出如下类似信息说明安装成功。

```output
tensor([[-0.6066,  6.3385,  0.0379,  3.3356],
        [ 2.9243,  3.3134, -1.5465,  0.1916],
        [-2.1807,  0.2008, -1.1431,  2.1523]], device='npu:0')
```

如需查看当前环境中已安装的Python、PyTorch和TorchNPU版本，请参见[查询版本](./references/check_installed_versions.md)。

## 源码编译

对于大多数用户，推荐直接使用预编译的Whl包安装PyTorch框架和TorchNPU插件，以简化安装流程并获得更稳定的使用体验。如需进行功能测试、二次开发或自定义构建，请参见[源码编译](./building_from_source.md)，从源代码完成编译并获取所需的Whl包。

## 安装扩展模块

对于大多数用户，安装PyTorch框架和TorchNPU插件后即可满足基本的训练与推理需求。但是，在特定开发场景下，可能还需要安装相应的扩展模块。例如，如需使用C++接口进行开发，请参见[编译libtorch_npu](./references/building_libtorch_npu.md)；如需开展计算机视觉任务，请参见[安装torchvision](https://pytorch.org/get-started/locally/)。
