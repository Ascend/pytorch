# torch-npu CI Docker Images

This directory manages the CI Docker images of the torch-npu project, including two types: **builder images** and **test images**. Each type supports x86_64 and aarch64 architectures.

Two versions are currently supported:

| Version directory | PyTorch version | Image base (x86_64) | Image base (aarch64) |
|---------|------------|-------------------|---------------------|
| `2.13/` | 2.13.0 | `pytorch/manylinux2_28-builder:cpu-v2.13.0-rc15` | `cpu-aarch64-v2.13.0-rc15` |
| `master/` | 2.14.0.dev20260708 (nightly) | `pytorch/manylinux2_28-builder:cpu` | `cpu-aarch64` |

## Image Types

| Type | Base | Purpose |
|------|------|------|
| **builder (x86_64)** | manylinux2_28-builder | Compiles and builds the torch-npu wheel package and includes a complete compilation toolchain |
| **builder (aarch64)** | manylinux2_28_aarch64-builder | Compiles and builds the torch-npu wheel package and includes a complete compilation toolchain |
| **test** | `ubuntu:22.04` | CI unit test runtime environment, including PyTorch CPU, CANN runtime, triton-ascend, and the test framework |

## Directory Structure

```text
.ci/docker/
├── README.md                      # This document
├── docker_build.sh                # Build entry script (distinguishes 2.13/master)
├── requirements-builder.txt       # Common pip dependencies for the Builder image
├── common/                        # Common shared scripts
│   ├── install_cann.sh            # Install the CANN toolkit (supports A1/A2/A3)
│   ├── install_triton.sh          # Install triton-ascend (requires passing the Python version)
│   └── install_obs.sh             # Install the Huawei OBS util
├── 2.13/                          # Specific to version v2.13.0
│   ├── requirements-test.txt      # Test image dependencies (torch 2.13.0)
│   ├── builder/
│   │   ├── Dockerfile.x86_64
│   │   └── Dockerfile.aarch64
│   └── test/
│       ├── Dockerfile.x86_64
│       └── Dockerfile.aarch64
└── master/                        # Specific to master (nightly)
    ├── requirements-test.txt      # Test image dependencies (torch nightly)
    ├── builder/
    │   ├── Dockerfile.x86_64
    │   └── Dockerfile.aarch64
    └── test/
        ├── Dockerfile.x86_64
        └── Dockerfile.aarch64
```

## Quick Build

```bash
# Builder image (without CANN)
./docker_build.sh torch-npu-builder-x86_64-torch2.13.0
./docker_build.sh torch-npu-builder-aarch64-torch2.13.0
./docker_build.sh torch-npu-builder-x86_64-torch-master
./docker_build.sh torch-npu-builder-aarch64-torch-master

# Test image (with CANN)
./docker_build.sh torch-npu-test-x86_64-cann-a1-py3.10-torch2.13.0
./docker_build.sh torch-npu-test-aarch64-cann-a2-py3.10-torch2.13.0
./docker_build.sh torch-npu-test-x86_64-cann-a1-py3.10-torch-master
./docker_build.sh torch-npu-test-aarch64-cann-a2-py3.10-torch-master
```

## Tag Naming Conventions

With reference to the upstream PyTorch `pytorch-linux-jammy-cuda12.4-cudnn9-py3-gcc11` pattern, the tag is the final image name:

**Builder** (without CANN):

```text
torch-npu-builder-<ARCH>-torch<PYTORCH_VERSION>
```

Here `<PYTORCH_VERSION>` can be `2.13.0` or `master` (nightly).

**Test** (with CANN runtime):

```text
torch-npu-test-<ARCH>-cann<CHIP>-py<PYTHON_VERSION>-torch<PYTORCH_VERSION>
```

| Field | Optional values |
|------|--------|
| IMAGE_TYPE | builder, test |
| ARCH | x86_64, aarch64 |
| CHIP | A1 (Atlas training products), A2 (Atlas A2 training products), A3 (Atlas A3 training products, test only) |
| PYTHON_VERSION | 3.10 (test only) |
| PYTORCH_VERSION | 2.13.0, master |

## Python Version Support

The Builder image supports the following Python versions (provided by the base image):

- Python 3.10 (cpython-3.10.20)
- Python 3.11 (cpython-3.11.15)
- Python 3.12 (cpython-3.12.13)
- Python 3.13 (cpython-3.13.14)
- Python 3.14 (cpython-3.14.6)

The Test image uses only the system Python 3.10.

## Mapping Between Product Series and CANN Versions

| Chip code name | Product series | CANN version |
|-----------|------|----------|
| A1 | Atlas training products | 9.1.0-beta.3 |
| A2 | Atlas A2 training products | 9.1.0-beta.3 |
| A3 | Atlas A3 training products | 9.1.0-beta.3 |
