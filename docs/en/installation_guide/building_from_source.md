# Building from Source

Source-code compilation applies to secondary development scenarios. For example, after developing custom operator adaptation, you can select the desired branch version and compile the PyTorch framework and the TorchNPU plugin yourself.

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

- Install the matching versions of the NPU driver and firmware and CANN software (Toolkit, ops, and NNAL), and configure CANN environment variables. For details, refer to *[CANN Software Installation](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/920/softwareinst/instg/instg_0000.html?OS=openEuler&InstallType=netyum)*.

    CANN software provides a process-level environment variable setting script. Before using the NPU to execute service code in training or inference scenarios, you must call this script. Otherwise, the service code cannot be executed.

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh
    ```

    The preceding commands use the default path after installation by the root user as an example. Replace it with the actual path of set\_env.sh.

- In a container scenario, the source installation of the TorchNPU plugin involves obtaining the community-provided base images, Python third-party libraries, and source code used for compilation from external networks. For network issues such as proxy configuration, refer to the [Docker official documentation](https://docs.docker.com/engine/cli/proxy/).

- In a container scenario, the Docker environment must be installed before installing TorchNPU. For details, see [Installing Docker](https://docs.docker.com/engine/install/).

- Before installing the dependencies required by different types of operating systems, check whether the source is available under the installation user. For example, to configure the Huawei mirror source, refer to the configuration method for the corresponding mirror source on the [Huawei Open Source Mirror Site](https://mirrors.huaweicloud.com/).

- Python 3.11 offers better scheduling (that is, dispatch) performance than Python 3.10. You are advised to use Python 3.11 or later.

## Installing the PyTorch Framework

For the specific steps, see the [PyTorch official website](https://github.com/pytorch/pytorch?tab=readme-ov-file#from-source).

## Installing the TorchNPU Plugin

To shorten the source build time, you can configure Ninja, Mold, and CCache by referring to [Build Acceleration](references/build_acceleration.md), or compile only the required targets.

The following steps use the installation of PyTorch 2.16.0 and Python 3.14.0 as an example.

- **Method 1 (Recommended): Container Scenario**
    
    1. Download the TorchNPU source code.

        ```bash
        git clone https://gitcode.com/Ascend/pytorch.git -b master --depth 1
        ```

    2. Build and start the container.

        We also provide a usable Dockerfile that can automatically detect the architecture and pull the corresponding image. You can read the README file in the directory (pytorch/docker/devel) for more information and build your own development environment according to its guidance. Alternatively, you can directly use the devcontainer tool to build the development environment.

        ```bash
        cd pytorch/docker/devel
        export DOCKER_BUILDKIT=1
        docker build --build-arg PY_VERSION=3.14 --build-arg TORCH_VERSION=2.16.0 --build-arg CANN_VERSION=9.2.5 --build-arg CANN_RELEASE_TRAIN=CANN%209.2.5 -t manylinux-builder:v1 .
        ```

        Or directly use the one-click container creation script builder.sh.

        ```bash
        cd pytorch/docker/devel
        export DOCKER_BUILDKIT=1
        bash builder.sh --python 3.14 --torch-version 2.16.0 --cann --cann-version 9.2.5 --cann-release-train CANN%209.2.5
        docker exec -it torch-npu-builder bash
        ```

        > [!NOTE]
        >
        > - The Dockerfile automatically pulls the corresponding image based on the current architecture (ARM/X86).
        > - If you need to specify more specific build parameters, refer to the README in the directory (pytorch/docker/devel).
        > - Be careful not to omit the "." at the end of the command.

        If you manually built the image using `docker build`, run the following command on the host to mount the source code and enter the container. Users who use `builder.sh` can directly proceed to step 3.

        ```bash
        docker run -it -v /{code_path}/pytorch:/home/pytorch manylinux-builder:v1 bash
        ```

        _{code_path}_ indicates the path to the TorchNPU source code. Replace it based on the actual situation.

        > [!NOTE]
        >
        > - A directly started container can only be used to compile the TorchNPU plugin.
        > - To run TorchNPU in the NPU environment in the container, ensure that the driver already exists on the host (which can be confirmed using the `npu-smi` command), and mount the driver when starting the container. For specific operations, refer to the README in the directory (pytorch/docker/devel).

    3. Compile and generate the Whl installation package.

       Before compilation, pay attention to whether the torch version installed in the environment is consistent with the TorchNPU version to be compiled. To change the version, use the following command:

       ```bash
       pip3 install torch==2.16.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu # Install the CPU version of torch as needed
       ```

        After environment preparation is complete, use the following command to compile:

        ```bash
        cd /home/pytorch
        bash ci/build.sh --python=3.14
        ```

        To specify another Python version, use --python=3.11, --python=3.12, --python=3.13, or --python=3.14.
        > [!NOTE]
        >
        > - The Release version is compiled by default. To compile the Debug version, set the environment variable `DEBUG=1` when executing the build command.
        > <!-- npu="950" id9 -->
        > - To enable the `put_signal`, `wait_signal`, and `barrier` signal synchronization interfaces in `torch.distributed._symmetric_memory`, configure the target architecture compilation environment variables (for example, `export NPU_SYMM_MEM_ARCH=dav-3510`) before running `bash ci/build.sh`. For details about the configuration, see [Compiling the Symmetric Memory Signal Kernel (Optional)](#symm_mem_build).
        > <!-- end id9 -->
        
    4. Install the generated TorchNPU plugin package in the runtime environment. If you install as a non-root user, append `--user` to the command.

        ```bash
        pip3 install --upgrade dist/torch_npu-2.16.0*-cp314-cp314-*.whl
        ```

        Change the TorchNPU package name in the command based on the actual situation.

- **Method 2: Physical Machine and Virtual Machine Scenarios**

    1. Install the system dependencies.

        1. Based on the operating system type, select the corresponding command to install the required dependencies.

            - openEuler, CentOS, Kylin, BCLinux, UOS V20, AntOS, AliOS, CTyunOS, CULinux, Tlinux, MTOS, vesselOS:

                1. Install the dependencies (except gcc and cmake).

                    ```bash
                    yum install -y patch libjpeg-turbo-devel dos2unix openblas git
                    ```

                2. Install gcc and cmake.

                    Install the corresponding gcc and cmake versions based on the actual situation. For version information and installation guidance, see [Table 1](#gcc_cmake).

            - Debian, Ubuntu, veLinux:

                1. Install the dependencies (except gcc and cmake).

                    ```bash
                    apt-get install -y patch build-essential libbz2-dev libreadline-dev wget curl llvm libncurses5-dev libncursesw5-dev xz-utils tk-dev liblzma-dev m4 dos2unix libopenblas-dev git
                    ```

                2. Install gcc and cmake.

                    Install the corresponding gcc and cmake versions based on the actual situation. For version information and installation guidance, see [Table 1](#gcc_cmake).

                    **Table 1** gcc and cmake version requirements<a id="gcc_cmake"></a>

                    |PyTorch Version|System Architecture|gcc Version|cmake Version|
                    |--|--|--|--|
                    |2.10.0|X86_64|13.3.0|3.18.4|
                    |2.10.0|AArch64|13.3.0|4.0.3|
                    |2.11.0|X86_64|13.3.0|3.18.4|
                    |2.11.0|AArch64|13.3.0|4.3.2|
                    |2.12.0|X86_64|13.3.0|3.18.4|
                    |2.12.0|AArch64|13.3.0|4.3.2|
                    |2.13.0|X86_64|13.3.0|3.18.4|
                    |2.13.0|AArch64|13.3.0|4.3.2|
                    |2.14.0|X86_64|13.3.0|3.18.4|
                    |2.14.0|AArch64|13.3.0|4.4.3|
                    |2.15.0|X86_64|13.3.1|3.18.4.post1|
                    |2.15.0|AArch64|13.3.1|4.4.5|
                    |2.16.0|X86_64|13.3.1|3.18.4.post1|
                    |2.16.0|AArch64|13.3.1|4.5.1|

                    > [!NOTE]
                    >
                    > Select the GCC and CMake versions based on the PyTorch version and system architecture in Table 1. For the GCC installation method, see the [GCC official installation guide](https://gcc.gnu.org/install/) and the installation instructions provided with the source package of the selected version. CMake can be obtained from the [official historical version directory](https://cmake.org/files/).
                    >
                    > After the installation is complete, run `gcc --version`, `g++ --version`, and `cmake --version` to check the versions actually used in the current environment before compilation.

        2. Install the environment dependencies.
    
            ```bash
            pip3 install pyyaml
            pip3 install setuptools
            pip3 install auditwheel
            pip3 install "nanobind>=2.9"
            ```

            If you install as a non-root user, append `--user` to the command, for example: **pip3 install pyyaml --user**.

    2. Compile and generate the Whl installation package of the TorchNPU plugin.
        1. Download the master branch code and enter the root directory of the TorchNPU plugin.

            ```bash
            git clone -b master https://gitcode.com/Ascend/pytorch.git
            cd pytorch
            ```

        2. Compile and generate the Whl installation package.

            Before compilation, pay attention to whether the torch version installed in the environment is consistent with the TorchNPU version to be compiled. To change the version, use the following command:

            ```bash
            pip3 install torch==2.16.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu # Install the CPU version of torch as needed
            ```

            After environment preparation is complete, use the following command to compile:

            ```bash
            bash ci/build.sh --python=3.14
            ```

            To specify another Python version, use --python=3.11, --python=3.12, --python=3.13, or --python=3.14.
            > [!NOTE]
            >
            > - The Release version is compiled by default. To compile the Debug version, set the environment variable `DEBUG=1` when executing the build command.
            > <!-- npu="950" id10 -->
            > - To enable the `put_signal`, `wait_signal`, and `barrier` signal synchronization interfaces in `torch.distributed._symmetric_memory`, configure the target architecture compilation environment variables (for example, `export NPU_SYMM_MEM_ARCH=dav-3510`) before running `bash ci/build.sh`. For details about the configuration, see [Compiling the Symmetric Memory Signal Kernel (Optional)](#symm_mem_build).
            > <!-- end id10 -->

    3. Install the generated TorchNPU plugin package in the pytorch/dist directory. If you install as a non-root user, append `--user` to the command.

        ```bash
        pip3 install --upgrade dist/torch_npu-2.16.0*-cp314-cp314-*.whl
        ```

        Change the TorchNPU package name in the command based on the actual situation.

<!-- npu="950" id11 -->
### Compiling the Symmetric Memory Signal Kernel (Optional)<a id="symm_mem_build"></a>

The default source compilation does not build the device-side signal kernel of NPUSHMEM symmetric memory (`libtorch_npu_symm_mem.so`). To use the `put_signal`, `wait_signal`, and `barrier` signal synchronization interfaces in `torch.distributed._symmetric_memory` (the `SymmetricMemory` handle returned by `symm_mem.rendezvous`) (for interface usage details, see [NPUSHMEM Symmetric Memory](../developer_notes/distributed/communication_strategy/npushmem_ops.md)), configure the compilation environment variables before running the compilation command (`bash ci/build.sh`). If the installation package does not contain the signal kernel, calling the preceding three interfaces at runtime will report an error and prompt you to recompile.

- **Supported scope**: Currently, only <term>Ascend 950PR&950DT products</term> are supported (corresponding to the compilation target architecture `dav-3510`), and it applies only to Python Whl installation package builds (the `BUILD_LIBTORCH` mode is not supported).
- **Toolchain requirements**: The build environment must have CANN 9.2.5 or later Toolkit installed (including the matching `bisheng` compiler, the device linker `ld.lld`, and the ACL runtime header files and libraries), and the CANN environment variables must be loaded before compilation.

The related compilation environment variables are described as follows:

|Environment Variable|Required|Description|
|--|--|--|
|`NPU_SYMM_MEM_ARCH`|Required|The target architecture of the symmetric memory signal kernel, which also serves as the kernel compilation switch. Currently, only `dav-3510` can be configured (corresponding to <term>Ascend 950PR&950DT products</term>). If it is not set or is empty, the signal kernel compilation is skipped.|
|`ASCEND_HOME_PATH`|Optional|The installation root directory of CANN Toolkit, used to locate the `bisheng` compiler, the device linker `ld.lld`, and the ACL header files and libraries. It is automatically set after the CANN `set_env.sh` script is executed. If it is not set, it also attempts to infer from the installation directory where `bisheng` is located.|
|`BISHENG`|Optional|The full path of the `bisheng` compiler executable file. If it is not set, the system automatically searches `ASCEND_HOME_PATH/bin`, `ASCEND_HOME_PATH/compiler/ccec_compiler/bin`, and `PATH` in sequence by default. If `bisheng` is not in the preceding default paths, you can specify it explicitly (if an invalid path is explicitly specified, the build reports an error directly).|

Before running `bash ci/build.sh` in a container or on a physical machine/virtual machine, configure the environment variables and compile as follows (using Python 3.14 as an example):

```bash
# 1. Load the CANN environment variables (replace the path with the actual path of set_env.sh, and CANN 9.2.5 or later is required)
source /usr/local/Ascend/cann/set_env.sh

# 2. Enable the symmetric memory signal kernel compilation and specify the target architecture (currently, only dav-3510 is supported)
export NPU_SYMM_MEM_ARCH=dav-3510

# (Optional) Explicitly specify the executable file path when bisheng is not in the CANN default path or PATH
# export BISHENG=/usr/local/Ascend/cann/compiler/ccec_compiler/bin/bisheng

# 3. Compile TorchNPU
bash ci/build.sh --python=3.14
```

> [!NOTE]
>
> - The build environment does not need to be equipped with a physical NPU card. You can build the Whl package in a compilation container or on a compilation machine where CANN 9.2.5 or later Toolkit and `bisheng` are installed, and then install it to the <term>Ascend 950PR&950DT products</term> runtime environment.
> - If `NPU_SYMM_MEM_ARCH` is set (for example, `dav-3510`) but `BISHENG` is not explicitly specified and the environment lacks a usable `bisheng`, `ld.lld`, or matching ACL interfaces, CMake outputs a prompt and skips the signal kernel compilation, and continues to generate a normal Whl package. After compilation, you can check the build log or confirm whether `torch_npu/lib/libtorch_npu_symm_mem.so` is included in the output.
<!-- end id11 -->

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

To view the versions of the installed Python, PyTorch, and TorchNPU installation packages in the current environment, see [Querying Versions](./references/check_installed_versions.md).
