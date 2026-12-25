# Custom Memory Allocator

## Introduction

Supports loading a custom NPU memory allocator from an so file.

## Application Scenarios

- Algorithm models with special memory requirements can customize memory allocation.
- Consider this feature if you want to make memory utilization more reasonable and enhance training performance.

## Usage Guide

Prototype:

```python
torch_npu.npu.NPUPluggableAllocator(path_to_so_file, alloc_fn_name, free_fn_name)
```

Parameters:

- `path_to_so_file`: (str) Path to the so file.
- `alloc_fn_name`: (str) Memory allocation function name (must match the function name in the C/C++ file).
- `free_fn_name`: (str) Name of the memory deallocation function (must match the function name in the C/C++ file).

For details about this interface, see the "[torch_npu.npu.NPUPluggableAllocator](https://gitcode.com/Ascend/op-plugin/blob/master/docs/en/custom_APIs/torch_npu-npu/torch-npu-npu-NPUPluggableAllocator.md)" section in Custom APIs.

## Usage Examples

The following example uses the CANN runtime to allocate and release device memory. The loaded C/C++ shared library must export two symbols that match the signatures. The C++ implementation uses `extern "C"` to preserve the symbol names.

```cpp
#include <sys/types.h>
#include <acl/acl_rt.h>

extern "C" void* my_malloc(ssize_t size, int, aclrtStream) {
    void* ptr = nullptr;
    if (aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS) {
        return nullptr;
    }
    return ptr;
}

extern "C" void my_free(void* ptr, ssize_t, int, aclrtStream) {
    aclrtFree(ptr);
}
```

Save the file as `pluggable_allocator_extensions.cpp`. After initializing the CANN environment, run the following command in the directory where the source file resides to build the shared library.

```bash
c++ -shared -fPIC -I"$ASCEND_HOME_PATH/include" \
    pluggable_allocator_extensions.cpp -L"$ASCEND_HOME_PATH/lib64" \
    -lascendcl -o pluggable_allocator_extensions.so
```

Run the following example in a new Python process.

```python
import torch
import torch_npu
# Load the allocator
new_alloc = torch_npu.npu.NPUPluggableAllocator('./pluggable_allocator_extensions.so', 'my_malloc', 'my_free')
# Swap the current allocator
torch_npu.npu.memory.change_current_allocator(new_alloc)
# This will allocate memory in the device using the new allocator
npu_tensor = torch.zeros(10, device='npu')
```

## Constraints

- Call `change_current_allocator` before the first NPU memory allocation in the current process. After the default allocator is initialized, it cannot be replaced through this interface.

- The `alloc_fn_name` memory allocation function name must match the function name in the C/C++ file.
- The `free_fn_name` memory deallocation function name must match the function name in the C/C++ file.
- See the product support table for [NPUPluggableAllocator](https://gitcode.com/Ascend/op-plugin/blob/master/docs/en/custom_APIs/torch_npu-npu/torch-npu-npu-NPUPluggableAllocator.md).
