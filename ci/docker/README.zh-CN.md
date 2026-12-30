# Ascend Pytorch Dockerfile 仓库

本目录用于存放构建多种平台 Docker 镜像的 `Dockerfile`。

## 从 Docker 容器构建 torch_npu

**克隆 torch-npu**

```Shell
git clone https://gitcode.com/ascend/pytorch.git --depth 1
```

**构建 Docker 镜像**

```Shell
cd pytorch/ci/docker/{arch} # {arch} 为 X86 或 ARM
docker build -t manylinux-builder:v1 .
```

如需配置 LCOV 环境，请按如下方式构建 Docker 镜像：

```Shell
cd pytorch/ci/docker/{arch} # {arch} 为 X86 或 ARM
docker build -t manylinux-builder:v1 --build-arg CONFIG_FOR_LCOV=1 .
```

**进入 Docker 容器**

```Shell
docker run -it -v /{code_path}/pytorch:/home/pytorch manylinux-builder:v1 bash
# {code_path} 为 torch_npu 源码路径
```

**编译 torch_npu**

以 Python 3.10 为例：

```Shell
cd /home/pytorch
bash ci/build.sh --python=3.10
```

使用 `--torch=<version>` 指定目标 PyTorch 版本（支持：2.13.0、2.14.0），环境中安装的 PyTorch 必须与之匹配。

```Shell
bash ci/build.sh --python=3.10 --torch=2.13.0
```
