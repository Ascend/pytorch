# TorchNPU安装包共享库

本文档介绍TorchNPU安装包的主要共享库，说明各共享库提供的能力及Python相关共享库的链接规则，适用于使用TorchNPU开发的用户。

## 共享库

TorchNPU安装包包含以下主要共享库：

- `libtorch_npu.so`提供TorchNPU的公开C++接口。
- `libtorch_npu_python.so`提供TorchNPU的Python绑定及相关适配功能。可通过`import torch_npu`使用TorchNPU的Python接口。

## 工程配置

使用TorchNPU开发时，Python相关共享库按以下规则链接。

- 直接引用PyTorch的`libtorch_python.so`导出的符号时，需要显式链接该库。
- 直接引用TorchNPU的`libtorch_npu_python.so`导出的符号时，需要显式链接该库。该库在运行时依赖`libtorch_python.so`。

如果已有工程在升级TorchNPU前依赖`libtorch_npu.so`提供或间接引入上述符号，升级后需要按上述规则更新链接配置。
