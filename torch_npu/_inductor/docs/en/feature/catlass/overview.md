# Catlass Feature Introduction

This document introduces the Catlass feature, explains how Catlass provides epilogue fusion for GEMM kernels in inductor-ascend, and provides usage samples together with autotune logs and output_code.py running results. It is intended for users who want to improve the performance of matrix multiplication operators in PyTorch compilation mode.

## Feature Introduction

In the field of deep learning, matrix multiplication (GEMM: general matrix multiplication; MM: matrix multiplication; BMM: batch matrix multiplication; MMADD: matrix multiply-add) is the core operation with the largest amount of computation. In the traditional PyTorch eager mode, matrix multiplication and the subsequent pointwise operators (such as the activation functions ReLU (rectified linear unit) and SiLU (Sigmoid Linear Unit), and Bias Add) are usually executed sequentially as independent kernels. This approach causes frequent kernel launch overhead and large amounts of global memory data transfer (I/O bottleneck), which severely affects performance.

The NVIDIA CUTLASS library provides highly optimized GEMM kernels and supports fusing custom post-processing operations in the Epilogue stage (the final stage of the kernel). By directly fusing some supported pointwise operators into GEMM kernels, you can significantly reduce memory access and kernel launch count, improving overall performance.

In the Ascend field, Catlass is positioned as the counterpart of NVIDIA Cutlass. To provide an equivalent solution in PyTorch compilation mode, we therefore introduce Catlass into inductor-ascend as well. On this basis, Catlass also supports epilogue fusion for some pointwise operators.

## How to Use the Catlass Feature

### Catlass Usage Sample

```python
import os

os.environ["TORCHINDUCTOR_MAX_AUTOTUNE"] = "1"  # Enable max autotune
os.environ["TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS"] = "CATLASS,ATen"  # Try tuning matmul operators with the CATLASS and ATen backends
os.environ["TORCHINDUCTOR_NPU_CATLASS_DIR"] = "/path/to/catlass/dir"  # Set the path of the Catlass library in the environment
os.environ["CATLASS_EPILOGUE_FUSION"] = "1"  # Enable the CV fusion of the Catlass epilogue
os.environ["TORCHINDUCTOR_CATLASS_ENABLED_OPS"] = "mm,addmm,bmm,grouped_mm" # Try CATLASS template tuning for matmul operators such as mm, addmm, bmm, and grouped_mm

import torch
import torch.nn.functional as F
from torch._dynamo.testing import rand_strided
import torch_npu


def forward_mm(a, b):
    x = torch.mm(a, b)
    x = F.silu(x)
    return x


torch_npu.npu.matmul.allow_hf32 = True

shapeA, strideA = (512, 256), (256, 1)
shapeB, strideB = (256, 1024), (1024, 1)
a = rand_strided(shapeA, strideA, device="npu", dtype=torch.float32)
b = rand_strided(shapeB, strideB, device="npu", dtype=torch.float32)

forward_mm = torch.compile(forward_mm, backend="inductor")  # Use PyTorch compilation mode and select backend "inductor"
compile_result = forward_mm(a, b)  # Obtain the running result
```

### Catlass Application Effects

#### During Compilation

During compilation, you can see the logs of the Catlass autotune process. For the preceding sample, the log output is similar to the following.

```output
[xxx] [INFO] [10987] profiler.py: CANN profiling data parsed in a total time of 0:00:02.025342
[xxx] [INFO] [10978] profiler.py: All profiling data parsed in a total time of 0:00:02.994265
AUTOTUNE mm(512x256, 256x1024)
  catlass_gemm_3 0.0083 ms 100.0% AtlasA5_BasicMatmulTla_MmadPingpong_GemmIdentityBlockSwizzle_3_0_80_128_256_80_128_64
  catlass_gemm_0 0.0085 ms 98.1% AtlasA5_BasicMatmulTla_MmadPingpong_GemmIdentityBlockSwizzle_3_0_128_160_128_128_160_48
  mm 0.0086 ms 96.9% 
  catlass_gemm_1 0.0088 ms 94.2% AtlasA5_BasicMatmulTla_MmadPingpong_GemmIdentityBlockSwizzle_3_0_112_96_256_112_96_64
  catlass_gemm_2 0.0107 ms 77.7% AtlasA5_BasicMatmulTla_MmadPingpong_GemmIdentityBlockSwizzle_3_0_128_80_256_128_80_64
SingleProcess AUTOTUNE benchmarking takes 3.5552 seconds and 2.3107 seconds precompiling for 5 choices
```

The sample above shows the autotune process in which inductor is tuning the matmul operation of shape (512, 256) x (256, 1024). The operator labeled "Catlass_xxx" is a Catlass operator under a different config, and the operator labeled "mm" represents the matmul operator corresponding to aclnn.

#### Running Result

When Catlass is selected as the optimal operator during autotune, you can see the corresponding Catlass operator in output_code.py under torch_compile_debug.

In the preceding sample, because the trailing Vector operator silu can also be CV-fused with Catlass, you finally see the following Catlass CV fusion operator in output_code.py.

```python
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.codegen.multi_kernel import MultiKernelCall
import torch_npu
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
import torch_npu
has_initialized = False
from torch_npu._C import _npu_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /tmp/torchinductor_root/xx/xxx.py
# Topologically Sorted Source Nodes: [x_1], Original ATen: [aten.silu]
# Source node to ATen node mapping:
#   x_1 => mul, sigmoid
# Graph fragment:
#   %sigmoid : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%mm,), kwargs = {})
#   %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mm, %sigmoid), kwargs = {})
catlass_fused_silu_0 = async_compile.catlass(r'''
#include <exception>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include <acl/acl.h>
#include <runtime/rt_ffts.h>
#include <tiling/platform/platform_ascendc.h>
#include <catlass/catlass.hpp>
#include <catlass/arch/arch.hpp>
#include <catlass/layout/layout.hpp>
#include <catlass/status.hpp>
#include <catlass/gemm/block/block_mmad.hpp>
#include <catlass/gemm/block/block_swizzle.hpp>
#include <catlass/gemm/dispatch_policy.hpp>
#include <catlass/gemm/gemm_type.hpp>
#include <catlass/gemm/device/device_gemm.hpp>
#include <catlass/gemm_coord.hpp>
#include <catlass/matrix_coord.hpp>
#include <catlass/epilogue/block/block_epilogue.hpp>
#include <catlass/epilogue/fusion/fusion.hpp>
#include <catlass/gemm/kernel/basic_matmul_tla_visitor.hpp>


// We compile all models with -fvisibility=hidden. Any symbols that need to be
// exposed in the final shared library must be declared with PT_EXPORT to make
// them visible.
#ifdef __GNUC__ // Applies to any compiler with GNU extensions (clang and g++)
#define PT_EXPORT __attribute__((__visibility__("default")))
#else
#ifdef _WIN32
#define PT_EXPORT __declspec(dllexport)
#else
#define PT_EXPORT
#endif
#endif

#define ACL_CHECK(status)                                                                    \
    do {                                                                                     \
        aclError error = status;                                                             \
        if (error != ACL_ERROR_NONE) {                                                       \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << error << std::endl;  \
        }                                                                                    \
    } while (0)

// Macro function for unwinding rt errors.
#define RT_CHECK(status)                                                                     \
    do {                                                                                     \
        rtError_t error = status;                                                            \
        if (error != RT_ERROR_NONE) {                                                        \
            std::cerr << __FILE__ << ":" << __LINE__ << " rtError:" << error << std::endl;   \
        }                                                                                    \
    } while (0)

using namespace Catlass;
using namespace tla;

// Macro function for unwinding Catlass errors.
#define CATLASS_CHECK(status)                                                                \
    do {                                                                                     \
        Catlass::Status error = status;                                                      \
        if (error != Catlass::Status::kSuccess) {                                            \
            std::cerr << __FILE__ << ":" << __LINE__ << " raise catlassError" << std::endl;  \
        }                                                                                    \
    } while (0)

bool IsNeedPadding(layout::RowMajor layout, uint32_t align)
{
    // If the stride is greater than 65536, padding is required to reduce the stride.
    if (layout.stride(0) < 65536) {
        return layout.stride(0) % align != 0;
    } else {
        return true;
    }
}

bool IsNeedPadding(layout::ColumnMajor layout, uint32_t align)
{
    // If the stride is greater than 65536, padding is required to reduce the stride.
    if (layout.stride(1) < 65536) {
        return layout.stride(1) % align != 0;
    } else {
        return true;
    }
}

bool IsNeedPadding(layout::zN layout, uint32_t align)
{
    return false;
}

bool IsNeedPadding(layout::nZ layout, uint32_t align)
{
    return false;
}

// When workspace_size is not a nullptr, populates requested workspace_size and returns.
// Otherwise, computes the Gemm kernel using the given workspace ptr.

extern "C" {
PT_EXPORT int catlass_fused_silu_0(const float* X, const float* W, const float* Y, const int M, const int N, const int K, size_t* workspace_size, uint8_t* workspace, aclrtStream stream) {
    try {
    uint8_t* deviceA = (uint8_t*)(X);
    uint8_t* deviceB = (uint8_t*)(W);
    uint8_t* deviceBias = nullptr;
    uint8_t* deviceC = (uint8_t*)(Y);


        uint32_t m = M;
    uint32_t k = K;
    uint32_t n = N;





    using EpilogueDispatchPolicy = Epilogue::EpilogueVisitor<false>;

using Accum = Catlass::Epilogue::Fusion::VisitorAccLoad<float>;

using Compute0 = Catlass::Epilogue::Fusion::VisitorCompute<
    Catlass::Epilogue::Fusion::Sigmoid, float
>;

using Compute1 = Catlass::Epilogue::Fusion::VisitorCompute<
    Catlass::Epilogue::Fusion::Mul, float
>;

using TvCompute1 = Catlass::Epilogue::Fusion::TopologicalVisitor<
    tla::tuple<
        tla::seq<>,
        tla::seq<0>,
        tla::seq<0, 1>
    >,
    Accum,
    Compute0,
    Compute1
>;

using LayoutTagD = Catlass::layout::RowMajor;
LayoutTagD tagD{512, 1024};
auto layoutD = tla::MakeLayoutFromTag(tagD);

using D = Catlass::Epilogue::Fusion::VisitorAuxStore<
    float, decltype(layoutD)
>;

using EVGD = Catlass::Epilogue::Fusion::TreeVisitor<
    D,
    TvCompute1
>;

typename EVGD::Arguments evg_args{
    {
            {},
        {},
        {}
    },
    {deviceC, layoutD}
};

constexpr uint32_t computeLength = 216 * 1024 / ((3 * sizeof(float))) / 2 / 32 * 32;



        using ArchTag = Arch::AtlasA5;
    constexpr bool enableUnitFlag = false;
    constexpr bool useHf32Mode = true;
    constexpr uint32_t l0cStages = 1;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l1aStages = 2;
    constexpr uint32_t l1bStages = 2;
    constexpr uint32_t l0aStages = 2;
    constexpr uint32_t l0bStages = 2;
    using DispatchPolicy = Gemm::MmadPingpong<ArchTag, enableUnitFlag, useHf32Mode, l0cStages, enableL1Resident, l1aStages, l1bStages, l0aStages, l0bStages>;
    using L1TileShape = Shape<Int<80>, Int<128>, Int<256>>;
    using L0TileShape = Shape<Int<80>, Int<128>, Int<64>>;

    using ElementA = float;
    using ElementB = float;
    using ElementC = float;
    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;

    using TileCopy = Gemm::Tile::PackedTileCopyTla<ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC>;
    using BlockMmad = Gemm::Block::BlockMmadTla<DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, void, TileCopy>;
    using BlockEpilogue = Epilogue::Block::BlockEpilogue<
        EpilogueDispatchPolicy,
        ArchTag,
        Int<computeLength>,
        EVGD,
        ElementC
    >;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using GemmKernel = Gemm::Kernel::BasicMatmulTlaVisitor<BlockMmad, BlockEpilogue, BlockScheduler>;


        GemmCoord problemShape{m, n, k};
    // Define the layout of each matrix
    LayoutTagA tagA{m, k};
    LayoutTagB tagB{k, n};
    LayoutTagC tagC{m, n};
    auto layoutA = tla::MakeLayoutFromTag(tagA);
    auto layoutB = tla::MakeLayoutFromTag(tagB);
    auto layoutC = tla::MakeLayoutFromTag(tagC);


    using GemmAdapter = Gemm::Device::DeviceGemm<GemmKernel>;

    auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    typename GemmKernel::Arguments arguments{
        problemShape, deviceA, layoutA, deviceB, layoutB, nullptr, {}, nullptr, evg_args
    };
    GemmAdapter gemm_op;

    if (workspace_size) {
        *workspace_size = gemm_op.GetWorkspaceSize(arguments);
        return 0;
    }

    {
        auto status = gemm_op.CanImplement(arguments);
        CATLASS_CHECK(status);
    }
    {
        auto status = gemm_op.Initialize(arguments, workspace);
        CATLASS_CHECK(status);
    }
    {
        auto status = gemm_op(stream, aicCoreNum);
        CATLASS_CHECK(status);
    }

    }
    catch (std::exception& e) {
        std::cerr << "Runtime error: " << e.what() << std::endl;
        return -1;
    }
    catch (...) {
        return -1;
    }
    return 0;
}
}
''', 'so', aot_compile=False, is_mix=True)


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1 = args
    args.clear()
    buf1 = empty_strided((512, 1024), (1024, 1), device='npu', dtype=torch.float32)
    with torch.npu.utils.device(0):
        torch.npu.set_device(0)
        workspace_0 = empty_strided((2097152, ), (1, ), device='npu', dtype=torch.uint8)
        stream0 = get_raw_stream(0)
        catlass_fused_silu_0.catlass_fused_silu_0(c_void_p(arg1_1.data_ptr()), c_void_p(arg0_1.data_ptr()), c_void_p(buf1.data_ptr()), 512, 1024, 256, None, c_void_p(workspace_0.data_ptr()), c_void_p(stream0))
        del workspace_0
        del arg0_1
        del arg1_1
    return (buf1, )
```
