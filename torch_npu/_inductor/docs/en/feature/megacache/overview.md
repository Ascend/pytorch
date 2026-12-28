# MegaCache Feature Introduction

This document introduces the MegaCache feature, which saves and restores the multi-level caches generated during torch.compile compilation in a unified way. It reduces the time spent re-executing graph capture, code generation, and kernel compilation during model cold start. It applies to users who compile models with torch.compile and want to reuse compilation caches.

## Feature Overview

MegaCache is an end-to-end cache reuse capability for the `torch.compile` compilation scenario. It saves and restores the multi-level caches generated during model compilation in a unified way, reducing the time spent on graph capture, dynamic graph analysis, code generation, kernel compilation, and autotune during model cold start. The PyTorch community positions MegaCache as a persistent compilation cache scheme that can be transferred across processes and across machines that meet compatibility conditions. Caches are exported and loaded through the `torch.compiler.save_cache_artifacts()` and `torch.compiler.load_cache_artifacts()` interfaces.

The main functions include:

- Supports the unified saving and loading of PRECOMPILE, PGO, AOT_AUTOGRAD, INDUCTOR, and AUTOTUNE caches.
- Supports dynamic shape compilation cache reuse.
- Supports reuse of compilation caches related to Catlass kernels.
- Supports cache reuse across different processes or machines when the hardware model and the software compilation environment are identical.

## How to Use

The basic MegaCache usage flow has two stages: **generate and save the cache** and **load and use the cache**.

### 1. Generate and Save the Cache

First, compile the model normally with `torch.compile` and warm up the model using representative input shapes. After the model finishes compiling, call `torch.compiler.save_cache_artifacts()` to export the MegaCache cache collected by the current process.

```python
import torch
import torch_npu

CACHE_FILE = "megacache_artifacts.bin"


class Model(torch.nn.Module):
    def forward(self, x):
        return torch.sin(x) + x


model = Model().npu()
compiled_model = torch.compile(model)

# Complete compilation and warm-up with representative inputs
x = torch.randn(1024, device="npu")
compiled_model(x)

# Export the MegaCache cache
artifacts = torch.compiler.save_cache_artifacts()
if artifacts is None:
    raise RuntimeError("No MegaCache artifact was generated")

artifact_bytes, cache_info = artifacts

with open(CACHE_FILE, "wb") as f:
    f.write(artifact_bytes)

print(cache_info)
```

`save_cache_artifacts()` returns the serialized cache data and the corresponding `CacheInfo`. If the current process has no cache to export, it may return `None`. In actual use, you only need to call this interface after the model finishes running and write the returned `artifact_bytes` to a file.

The following is an example of the generated cache information. The specific artifact keys and their quantity are determined by the model and the actual compilation result:

```json
{
  "artifacts": {
    "inductor": [
      "fa5fwpqwtyezsgbqlsfxsvvrcnct4fsexnqjfwuvmyawzomjfsoj"
    ],
    "aot_autograd": [
      "a4qzwifxbq5hxx335cg6inm5nnerbioysxdlz4ssceshq5aylm5l"
    ],
    "autotune": [
      "yi/8d4a35b42a081de7bb7d107ae87118262b3e7d539e4712b138e6925aefde5ba4.best_config",
      "..."
    ],
    "precompile": [
      "63aed6eacc3c99d2c4dba4bfb80334da1d105563d98bd58ec6da23290fad66c7"
    ]
  }
}
```

The PRECOMPILE cache is currently an experimental community feature that can further expand the cache scope. It is disabled by default. To enable it, configure the following:

```bash
export TORCH_CACHING_PRECOMPILE=1
```

### 2. Load and Use the Cache

In a new process or on a new machine, first read the saved MegaCache file and load the cache through `torch.compiler.load_cache_artifacts()`, then call `torch.compile` in the normal way and run the model.

```python
import torch
import torch_npu

CACHE_FILE = "megacache_artifacts.bin"

# Read the saved MegaCache file
with open(CACHE_FILE, "rb") as f:
    # Load the serialized artifacts into the compilation cache
    cache_info = torch.compiler.load_cache_artifacts(f.read())

if cache_info is None:
    raise RuntimeError("Failed to load MegaCache artifact")


class Model(torch.nn.Module):
    def forward(self, x):
        return torch.sin(x) + x


model = Model().npu()

# Determine whether the cache is hit during compilation through the cache lookup mechanism
compiled_model = torch.compile(model)

# Warm up with the same representative input shapes as on the saving side
x = torch.randn(1024, device="npu")
compiled_model(x)
```

`load_cache_artifacts()` restores the serialized artifacts to the corresponding compilation cache. You still need to call `torch.compile` normally afterwards; the compilation pipeline determines whether the cache is hit through the original cache lookup mechanism.

## Usage Constraints

- CppWrapper is not yet supported. CppWrapper saves related binary files separately and has not been included in the MegaCache Artifact packaging scope.

## Device Support

<term>Ascend 950DT products</term>
