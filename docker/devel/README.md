# TorchNPU Development Image

This directory provides Dockerfiles and build scripts for producing TorchNPU build and development images: the `builder` image provides the TorchNPU compilation environment (without CANN), and the `dev` image adds the CANN runtime environment on top of it. Before using this document, run `npu-smi info` to check whether the host machine has the NPU driver installed, and determine whether the `dev` image can be used for development based on the result.

## 1 Image Introduction

The Dockerfile uses a multi-stage build and consists of three stages:

```Text
base        manylinux + *Python symlinks* + *pip source* + *base system packages* (curl/wget/git/libgomp...)
  └── builder   base + gcc-toolset + cmake + *PyTorch CPU dependencies* (torch/numpy/pyyaml)  ← *compilation environment*
        └── dev     builder + CANN (Toolkit + Ops + *NNAL optional*)  ← *runtime environment*
```

- **builder** (default): for compiling the TorchNPU wheel; does not include CANN
- **dev**: based on builder, adds the CANN runtime environment; inherits the full compilation toolchain and supports recompilation directly in the container

> The Dockerfile automatically pulls the corresponding image based on the current architecture (ARM/X86).
> The driver is not included in the image; install it on the host machine.
> Compiling TorchNPU from source requires a CPU version of PyTorch installed in advance. The PyTorch CPU version preinstalled in the image is, by default, the version corresponding to the v2.14.0 branch (`torch==2.14.0`). Specify a stable version (for example, `2.13.0`) through the build argument `TORCH_VERSION`; see [Build Argument Reference](#build-argument-reference) for details.

## 2 Image Build

```Shell
cd pytorch/docker/devel
export DOCKER_BUILDKIT=1
```

### 2.1 Building with docker build

#### Build Argument Reference

| ARG | Default | Description | Applicable Stage |
|-----|--------|------|---------|
| `PY_VERSION` | `3.10` | Python version; installs dependencies for the corresponding version only | all |
| `TORCH_VERSION` | `2.14.0` | PyTorch version in `x.x.x` format (for example, `2.14.0`) or a dev version (for example, `2.15.0.dev20260928`); dev versions install from the nightly source | all |
| `DEVTOOLSET_VERSION` | `13` | GCC toolset version | builder |
| `CANN_VERSION` | `9.2.0` | CANN version number | dev |
| `CANN_PRODUCT` | `910b` | CANN operator package product type | dev |
| `INSTALL_NNAL` | `0` | Whether to install the NNAL neural network acceleration library | dev |
| `CANN_RELEASE_TRAIN` | - | CANN release version; specify manually only when `CANN_VERSION` differs from the default | dev |

#### Usage Examples

##### Scenario 1: Building the builder Image

```Shell
docker build -t manylinux-builder:v1 \
    --target builder \
    --build-arg PY_VERSION=3.10 \
    .
```

##### Scenario 2: Building the dev Image

```Shell
docker build -t manylinux-builder:v1 \
    --target dev \
    --build-arg TORCH_VERSION=2.14.0 \
    --build-arg PY_VERSION=3.10 \
    --build-arg CANN_VERSION=9.2.0 \
    --build-arg CANN_PRODUCT=910b \
    .
```

> The dev stage is based on builder, inherits the full compilation toolchain and Python dependencies, and then adds CANN.
> When specifying a non-default CANN version, provide `CANN_RELEASE_TRAIN` as well; see [Build Argument Reference](#build-argument-reference) for details.
> **About CANN versions and release trains**: The CANN `.run` packages on OBS are stored in directories by release train (for example, `CANN%209.2.T1`, `CANN%209.2.0`), and the directory name cannot be derived automatically from the version number. Therefore, when `CANN_VERSION` differs from the default `9.2.0`, you must also specify the corresponding release version through `CANN_RELEASE_TRAIN`; otherwise, the build exits with an error. Go to the [CANN installation and deployment page](https://www.hiascend.com/cann/download), select the target CANN version, read the corresponding installation guide, and confirm the release train directory name from the package download URL.

#### CANN Product Mapping

| Product Code | Corresponding Product |
|----------|----------|
| `910b` | Atlas A2 training series |
| `910` | Atlas training series |
| `310p` | Atlas inference series |
| `310b` | Atlas 200I/500 A2 inference |
| `A3` | Atlas A3 series |
| `950` | Atlas 350 accelerator card |

### 2.2 Building with the Script

> `builder.sh` is a **Linux build script** that automatically builds the image and starts the container.

#### Parameter Description

| Parameter | Description |
|------|------|
| `-p, --python VERSION` | Python version: 3.10, 3.11, 3.12, 3.13, 3.14 (default: 3.10) |
| `--torch-version VER` | PyTorch version in `x.x.x` format (for example, `2.13.0`) or a dev version (for example, `2.15.0.dev20260928`; default: 2.14.0) |
| `--no-cache` | Build the image without the Docker cache |
| `--cann` | Build the dev image (with the CANN runtime environment); build the builder image by default |
| `--cann-version VER` | CANN version (default: 9.2.0) |
| `--cann-product PROD` | CANN product type: 950, A3, 910b, 910, 310p, 310b (default: 910b) |
| `--cann-release-train VER` | CANN release version, for example, `CANN%209.2.0`. **Required** when `--cann-version` differs from the default |
| `--nnal` | Install the CANN NNAL neural network acceleration library (use with `--cann`) |
| `-h, --help` | Display help information |

#### Usage Examples

```Shell
bash builder.sh                                          # default: Python 3.10, without CANN
bash builder.sh -p 3.11                                  # use Python 3.11
bash builder.sh --cann                                   # with CANN (default 910b ops)
bash builder.sh --cann --cann-product A3                 # with CANN for Atlas A3
bash builder.sh --cann --cann-version 9.0.0 \
    --cann-release-train CANN%209.0.0 \
                                                         # specify the CANN version (must also provide the corresponding release train)
bash builder.sh --cann --nnal                            # with CANN + NNAL
bash builder.sh --cann --no-cache                        # with CANN and no cache
```

## 3 Starting the Container

> TorchNPU **compilation** does not require CANN or the driver; CANN and the NPU driver are needed only at **runtime** (`import torch_npu`, calling NPU operators). Therefore, choose the startup method according to the image type.
>
> If the image is built through `builder.sh`, the script automatically builds the image and starts the container; run the `docker exec` command below to enter the container. The remaining commands in this section apply only when the container must be started manually after running `docker build`.

### Scenario 1: builder Image

Only the source code needs to be mounted; NPU driver pass-through is not required. Run the following commands in the `pytorch/docker/devel` directory, the same working directory used in the manual build steps:

```Shell
docker rm -f torch-npu-builder 2>/dev/null

docker run -d --rm \
    --name torch-npu-builder \
    -v $(pwd)/../..:/home/pytorch \
    -e PY_VERSION=3.10 \
    manylinux-builder:v1 \
    tail -f /dev/null
```

### Scenario 2: dev Image

Pass through the NPU driver, device nodes, and the npu-smi tool:

```Shell
docker rm -f torch-npu-builder 2>/dev/null

docker run -d --rm \
    --name torch-npu-builder \
    --privileged \
    -v /dev:/dev \
    -v $(pwd)/../..:/home/pytorch \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons \
    -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi \
    -v /var/log/npu:/usr/slog \
    -e PY_VERSION=3.10 \
    -e LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/base:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver \
    manylinux-builder:v1 \
    tail -f /dev/null
```

Parameter description:

| Parameter | Purpose |
|------|------|
| `--privileged -v /dev:/dev` | Pass through all NPU character devices (davinci*/davinci_manager/devmm_svm/hisi_hdc) to avoid specifying `--device` for each one |
| `-v /usr/local/Ascend/driver` | Host machine driver libraries and firmware, required by the CANN runtime |
| `-v /usr/local/Ascend/add-ons` | Driver add-on components (for example, profiler) |
| `-v /usr/local/sbin/npu-smi` | NPU status tool (depends on the .so files under driver/lib64) |
| `-v /var/log/npu` | NPU log output directory |
| `-e LD_LIBRARY_PATH=...` | Lets npu-smi and CANN find dependencies such as `libc_sec.so`/`libdrvdsmi_host.so` |

Verify that the NPU is visible in the container:

```Shell
docker exec torch-npu-builder npu-smi info
```

If the output lists the NPU cards, the mount succeeded.

> `--privileged` only simplifies device pass-through. For minimal privileges, replace it with explicit `--device=/dev/davinci0 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc` (each card needs its own `--device`).

Enter the container:

```Shell
docker exec -it torch-npu-builder bash
```

## Appendix: Windows Environment Reference

> This appendix is for Windows users only. On Windows, the bash required by `builder.sh` is usually unavailable (the WSL entry `bash.exe` points to the `docker-desktop` distribution by default, which is not a full Linux), and MSYS path conversion causes `docker run -v` mounts to fail. It is recommended to run the workflow described earlier with equivalent PowerShell commands.

The main differences between Windows and Linux command formats:

- **Working directory**: Enter the `pytorch\docker\devel` directory.
- **Path separator**: Use the backslash `\` instead of the forward slash `/`.
- **Line continuation**: PowerShell uses the backtick `` ` `` instead of the backslash `\`.
- **Mount path**: Use the Windows style (`E:\...`); Docker Desktop for Windows converts it automatically. Do not use the MSYS style (`/e/...`).
- **Error redirection**: When removing an existing container, use `2>$null` instead of `2>/dev/null` to suppress error output.

Refer to the Linux workflow described earlier and rewrite the relevant commands as equivalent PowerShell commands according to the rules above.
