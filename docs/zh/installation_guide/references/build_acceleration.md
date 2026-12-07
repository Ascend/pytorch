# 编译加速

本文介绍TorchNPU源码构建的编译加速方法，涵盖Ninja、mold、ccache的使用及按需编译目标。在使用之前，请参考[源码编译](../building_from_source.md)完成环境准备。

> [!NOTE]
>
> 以下操作命令均需在TorchNPU源码根目录执行。

## 使用Ninja构建

CMake默认使用Makefile生成器。安装Ninja构建系统可以显著加快编译速度。

本项目`setup.py`会自动检测Ninja环境，其配置规则如下：
 
- 设置`CMAKE_GENERATOR`时使用指定的生成器。例如，`CMAKE_GENERATOR=Ninja`使用Ninja；指定其他生成器时，即使PATH中有`ninja`也不会自动切换。
 
- 若未设置CMAKE_GENERATOR，系统会自动检测PATH中是否存在ninja，若存在，则默认启用Ninja构建；否则使用默认生成器。

安装命令如下：

```bash
pip install ninja
```

安装完成后，无需额外配置，后续编译即可自动生效。若此前已执行编译，安装Ninja后需要清理构建缓存。

清理构建缓存命令如下：

```bash
python setup.py clean
```

## 使用mold链接器

在频繁修改代码并重新编译的开发循环中，链接阶段会成为性能瓶颈。相比Linux发行版默认的GNU ld链接器，mold链接器具有显著的速度优势，能大幅度缩短构建时间，提升开发体验。

本项目的`CMakeLists.txt`文件已集成了链接器自动检测逻辑，优先检测mold链接器，若存在则自动通过`-fuse-ld=mold`参数来启用。

安装命令如下：

```bash
sudo apt install mold
# 或从源码安装：https://github.com/rui314/mold
```

安装成功后，重新编译即可自动生效。若需确认链接器是否正确启用，可检查编译输出中的链接选项是否包含`-fuse-ld=mold`。

## 使用ccache

尽管CMake的依赖跟踪机制能识别文件变化，但是某些场景下，仍可能触发重复编译。引入ccache可以有效避免重复编译，显著减少重复编译时间。

本项目的`CMakeLists.txt`文件已集成ccache自动检测逻辑，安装ccache后即可自动启用。为了获得最佳效果，建议根据实际环境调整ccache配置，例如缓存目录、缓存大小、压缩等。

安装命令如下：

```bash
sudo apt install ccache
# 或
sudo yum install ccache
```

验证ccache是否生效：

1. 执行一次完整编译。
2. 记录`ccache -s`中的缓存命中数。保留ccache缓存，清理构建目录后，用相同配置重新编译，再运行`ccache -s`。命中数增加说明本次编译复用了缓存。

如果编译速度没有提升，请检查编译缓存文件（`build/CMakeCache.txt`）中的`CMAKE_C_COMPILER_LAUNCHER`和`CMAKE_CXX_COMPILER_LAUNCHER`变量是否包含ccache：

```cmake
//C compiler launcher
CMAKE_C_COMPILER_LAUNCHER:PATH=/usr/bin/ccache

//CXX compiler launcher
CMAKE_CXX_COMPILER_LAUNCHER:PATH=/usr/bin/ccache
```

## 仅编译所需目标

如果只需重新构建`libtorch_npu.so`，为避免全量编译耗时，可仅编译目标文件。

进入构建目录及编译命令如下：

```bash
cd build && ninja torch_npu
```

若环境中未安装Ninja，可将命令中的ninja替换为make。
