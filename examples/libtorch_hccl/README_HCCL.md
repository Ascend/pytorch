# HCCL AllReduce Example

This is a standalone HCCL collective communication test case for verifying the ProcessGroupHCCL functionality on NPU devices.

## File Description

- `allreduce_hccl.cpp` - HCCL allreduce example code
- `CMakeLists.txt` - standalone CMake build file
- `libtorch_hccl.sh` - run script

## Build

### 1. Environment Preparation

CMakeLists.txt automatically detects the libtorch installation path from the Python environment.

**Automatic detection** (recommended):

- Ensure that torch is installed in the Python environment
- CMake automatically obtains the path from Python

**Manual specification** (optional):

```bash
# If automatic detection fails, set the environment variables manually
export TORCH_INSTALL_DIR=/path/to/torch  # usually under site-packages/torch
export TORCH_NPU_INSTALL_DIR=/path/to/torch_npu
```

### 2. Build the Example

```bash
cd examples/libtorch_hccl
mkdir build && cd build
cmake ..
make
```

## Run

### Method

```bash
cd examples/libtorch_hccl
chmod +x libtorch_hccl.sh
./libtorch_hccl.sh
```

Customize the number of processes:

```bash
NUM_PROCESSES=4 ./libtorch_hccl.sh
```

## Expected Output

```text
*Starting the HCCL allreduce example*: rank=0, size=2
*NPU device 0 initialization completed*
*Created 10 tensors on NPU device 0*
*Submitted 10 allreduce operations*
*All operations completed!*
*First element of tensor 0*: 2.0
*First element of tensor 1*: 2.0
*First element of tensor 2*: 2.0
*HCCL allreduce example completed successfully!*
```

The value `2.0` is the result of an allreduce sum of an all-ones tensor across 2 processes (1+1=2).

## Code Description

The example demonstrates the following key steps:

1. **NPU device initialization**: Use `torch_npu::init_npu("npu:0")` to initialize the device
2. **Create ProcessGroupHCCL**: for NPU collective communication
3. **Create tensors**: create tensors on the NPU device
4. **Run allreduce**: perform a global reduction on the tensors
5. **Verify results**: check whether the reduction result is correct
6. **Resource cleanup**: call `torch_npu::finalize_npu()` to release resources

## Notes

- Ensure that the NPU device is available and CANN is installed correctly
- After using the NPU device, call `torch_npu::finalize_npu()` to release resources
- All processes must start at the same time to work correctly
- libtorch is usually installed under the site-packages/torch directory of Python
- libtorch_npu is usually built and installed with the build_libtorch_npu.py script
