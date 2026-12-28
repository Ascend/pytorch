# Automatic Tiling Optimization

## Overview

This feature targets Ascend 950PR&950DT products with PyTorch v2.13.0. It enables the Inductor-Ascend module to automatically generate candidate tiling sets for fused operators. In Inductor, VV (Vector-Vector) fused operators are flexible and varied, including pointwise operators, reductions, and operators with scattered memory access. These dynamically generated fused operators must find the optimal tiling (including compilation options) on Ascend devices to fully realize their compute performance. Because of differences from the GPU microarchitecture, Inductor-Ascend splits one dimension twice to reduce the hardware scheduling overhead caused by launching too many logical cores:

1. Inter-core splitting: controls the total amount of data processed by each core (equivalent to controlling the number of launched logical cores).
2. Intra-core splitting: controls the amount of data moved in a single computation, commonly known as the tiling size.

This makes tiling tuning on NPUs much more complex than on GPUs. The number of selectable candidate tiling configurations is often very large (100k+). Searching over all these candidate tilings would cause unacceptable tuning time overhead. Therefore, it is important to design an automatic tiling-generation algorithm that keeps the number of candidate tiling configurations moderate while ensuring that the best-performing tiling is in the candidate set as much as possible.

After a tiling candidate set is generated for fused operators through the automatic tiling-generation algorithm, the best-performing tiling configuration must be found in this set. A model may contain hundreds or thousands of fused operators, and a single fused operator may have hundreds or thousands of tiling configurations. If the search process runs fully serially, the overall search time overhead becomes very long. Therefore, consider how to accelerate the autotune search through parallelism. At the same time, the optimal configuration of a fused operator must be cached to avoid repeated search overhead in subsequent runs.

## Key Concepts

### Tiling (Splitting)

Tiling is a core concept in compute optimization. It decomposes large loop or array computations into small blocks (tiles or blocks) to match the hardware cache or shared memory size, reduce memory access overhead, and improve locality. In Inductor, tiling is mainly applied to Triton kernels (GPU), splitting high-dimensional tensor operations into block-level computations.

Key subconcepts:

+ Tile Size: the size of each block (for example [32, 32]), which must be tuned based on matrix dimensions, register pressure, and shared memory.
+ Block: the execution unit of each core in Triton.
+ SubBlock: the execution unit of each loop iteration.

### Autotune (Automatic Tuning)

Autotune is the parameter search mechanism in Inductor. It tests multiple configurations (tile sizes, thread blocks, fusion strategies, and so on) at compile time and selects the best-performing version. Inductor supports multiple autotune levels, such as max-autotune.

Key subconcepts:

+ Heuristics: preset rules that quickly narrow the search space (for example, select tiles based on matrix size).
+ Profiling: actually run small benchmarks to test the performance of different configurations.

## Purpose

### Purpose of Tiling

+ Optimize memory access: split large matrices or convolutions into small blocks to reduce global memory reads and writes and improve the cache hit rate (locality).
+ Support fusion: after tiling, adjacent operations are easy to fuse (for example matmul + add + relu into a fused kernel).
+ Handle dynamic shapes: support variable-size tiling through SymPy symbolic indexing.
+ Overall improvement: improve training or inference speed by 10-50% (depending on the operation), especially for GEMM, conv, and reduction.

### Purpose of Autotune

+ Automatic selection: avoid manual parameter tuning and automatically find the best tile size, block config, and so on for the hardware or input.
+ Balance compile time and runtime performance: max-autotune accepts a longer compile time in exchange for higher runtime speed.
+ Adapt to backends: autotune across backends such as Triton, CUTLASS, and C++ template to improve cross-hardware compatibility.
+ Use multi-process, multi-kernel concurrent compilation, and multi-threaded concurrent compilation of each tiling config within a single kernel, to accelerate the precompile phase.

Combined effect of Tiling and Autotune: Autotune automatically tests multiple tiling configurations and selects the best tile size or block to achieve adaptive performance.

## Principles

### Principles of Tiling

+ Loop Decomposition: the Loop-level IR of Inductor splits high-dimensional loops into tiled blocks (for example [XBLOCK, YBLOCK]). Each block computes a small piece of data using shared memory or registers.
+ Symbolic Representation: use SymPy symbols (for example i0 = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)) to represent indices, supporting dynamic shapes and masking (offsets < size).
+ Fusion compatibility: after tiling, horizontal or vertical fusion is easy (for example matmul + relu in the same tiled kernel).
+ On-device (NPU/GPU) implementation: in a @triton.jit kernel, tiling is implemented through tl.arange and mask; the CPU uses C++ loop nesting.
+ Performance principle: reduce memory bandwidth consumption and improve arithmetic intensity (the compute-to-memory-access ratio).

### Principles of Autotune

+ Search Space: define heuristics (preset rules) to narrow the candidates (for example tile sizes [16,32,64] and thread blocks [128,256,512]).
+ Profiling: run a small benchmark at compile time, measure the runtime of each configuration, and select the fastest one.
+ Multi-Backend: autotune selects the best across backends (such as Triton, CUTLASS, and C++ template).
+ Compile-Time Overhead: in max-autotune mode, autotune happens during the first compilation, which increases the time, but subsequent runs are faster.
