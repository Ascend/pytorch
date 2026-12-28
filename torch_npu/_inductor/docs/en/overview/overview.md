# Overview

This document introduces the software stack composition and logical architecture of Inductor-Ascend and describes its graph mode backend, automatic operator fusion, and fallback processing on Ascend hardware. It is intended for users who read this document for the first time and need guidance on installation, quick start, feature tuning, and performance analysis.

## Architecture

## Introduction

Building on the capabilities inherited from the community PyTorch Inductor, Inductor-Ascend provides affinity improvements and optimizations for Ascend hardware. Its goals are to provide an Ascend-affinity torch.compile graph mode backend, to support automatic operator fusion based on Triton, and to support dynamic shapes.

As shown in Figure 1, the execution flow of Inductor-Ascend is similar to that of the community Inductor. It is embedded in TorchNPU. When you enable the graph mode backend with torch.compile(backend="inductor"), Inductor-Ascend receives the FX Graph captured by Dynamo, performs graph optimization, fusion, and compilation, and generates the Ascend-affinity fused operator Triton DSL or catlass DSL. Finally, Triton-Ascend and AscendNPU-IR compile and optimize it to generate Ascend instruction machine code (binary).

Similar to the community Inductor, for operators (AtenOp) that cannot participate in fusion, Inductor-Ascend handles them through fallback, that is, fallback to ACLNN operators, hand-written AscendC operators, and so on.

Figure 1 Graph mode - automatic fusion - software stack
<div align="left">
  <img src="overview_arch.svg" width="70%">
</div>

The current Inductor-Ascend logical components are shown in Figure 2. The core components are graph optimization, lowering, scheduling, and CodeGen. In addition, for the Ascend 950DT products SIMT, Inductor supports discrete memory access operator fusion based on SIMD+SIMT, introduces the Catlass operator template library to support mm/bmm/addmm/groupmm and their fusion with pointwise/broadcast operators such as ReLU, supports flex attention, dynamic shapes, CppWrapper, AOTI, and so on. (See the following table for related common concepts.)

Figure 2 Inductor-Ascend logical architecture diagram
<div align="left">
  <img src="inductor_arch.svg" width="80%">
</div>

## Usage Constraints

<term>Ascend 950DT products</term>

## Common Concepts

| Name | Description |
|---|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Eager mode | A single-operator execution mode supported by PyTorch (without torch.compile). Its characteristics are described below. Click the [PyTorch graph mode performance optimization blog](https://pytorch.org/blog/optimizing-production-pytorch-performance-with-graph-transformations/) for the PyTorch official introduction. It has two characteristics: (a) Immediate execution: each computation operation is executed immediately after it is defined, without building a computation graph. (b) Dynamic graph execution: each run is executed according to the actual control flow without statically building a computation graph.                 |
| Graph mode | Generally refers to the model execution mode accelerated with torch.compile.                                                                                                                                                                                                                |
| ATen | The full name is A Tensor Library, which is the low-level core function library for PyTorch tensor computation. These functions are usually called ATen operators and are responsible for all tensor operations (such as addition, subtraction, multiplication, division, matrix operations, and so on). Click the [ATen source code](https://github.com/pytorch/pytorch/tree/main/aten/src/ATen) for the PyTorch official details                                                                        |
| FX Graph | Functionality Graph, an intermediate data structure used in PyTorch to represent the model computation flow. It generates a computation graph through symbolic code tracing and converts Python code into an intermediate representation (IR, Intermediate Representation) to implement dynamic adjustment and optimization of the computation graph (such as quantization and pruning). Click the [torch.fx official documentation](https://docs.pytorch.org/docs/stable/fx.html) for torch.fx details.                              |
| Triton-Ascend | A Triton compilation framework built for the Ascend platform, designed to enable Triton code to run efficiently on Ascend hardware. Click the [Triton-Ascend GitHub repository](https://github.com/triton-lang/triton-ascend) for details                                                                                                                                    |
| AscendNPU-IR | AscendNPU IR (AscendNPU Intermediate Representation) is an intermediate representation built on MLIR (Multi-Level Intermediate Representation) and used when compiling Ascend-affinity operators. It provides complete Ascend expression capability, improves the computing efficiency of Ascend AI processors through compilation optimization, and supports enabling and deep tuning of Ascend AI processors through ecosystem frameworks. Click the [AscendNPU-IR repository](https://gitcode.com/Ascend/AscendNPU-IR) for details |
| Catlass | CATLASS (CANN Templates for Linear Algebra Subroutines), known in Chinese as the Ascend operator template library, is a code library focused on providing high-performance basic templates for matrix multiplication operators. Click the [Catlass repository](https://gitcode.com/cann/catlass) for details|
| Graph optimization | One of the core components of Inductor. Its main function is to optimize the FX Graph, for example, eliminating redundant nodes, performing equivalent replacement, and constant expansion.|
| Lowering | One of the core components of Inductor. Its function is to convert, normalize, and sink the upper-level FX Graph step by step into the low-level IR of Inductor, paving the way for subsequent fusion and Triton code generation.|
| Scheduling | One of the core components of Inductor. Its function is to fuse the Inductor IR (horizontal fusion and vertical fusion).|
| CodeGen | One of the core components of Inductor. Its function is to generate code for fused operators, including Triton Kernel code (NPU) and C++/OpenMP code (CPU).|
| SIMT | Single Instruction, Multiple Threads. Click the [SIMT vs SIMD popular science blog](https://www.glick.cloud/blog/simt-vs-simd-parallelism-in-modern-processors) for details.|
| SIMD | Single Instruction Multiple Data. Click the [SIMT vs SIMD popular science blog](https://www.glick.cloud/blog/simt-vs-simd-parallelism-in-modern-processors) and the [CUDA Programming Guide: Writing CUDA Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) for details.|
| FlexAttention | FlexAttention is a flexible, high-performance attention programming model introduced in PyTorch 2.5+. Its core idea is to customize any attention variant with a few lines of PyTorch code while achieving extreme performance. Click the [PyTorch FlexAttention blog](https://pytorch.org/blog/flexattention/) and the [FlexAttention arXiv paper](https://arxiv.org/abs/2412.05496) for details.|
| Dynamic shapes | Refers to the situation where the shapes of operator input tensors are not fixed, which is common with variable BatchSize and SeqLen. Click the [PyTorch dynamic shapes blog](https://ianbarber.blog/2025/04/04/dynamic-shapes-in-pytorch/) and the [PyTorch official dynamic shapes documentation](http://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html) for details.|
| CppWrapper | Used to generate C++ call code to replace the default Python wrapper, reducing the Python overhead of the model during inference after torch.compile. Click the [Inductor CppWrapper tutorial](https://docs.pytorch.org/tutorials/unstable/inductor_cpp_wrapper_tutorial.html) for details.|
| AOTInductor | Designed to process exported PyTorch models, optimize them, and generate dynamic link libraries and other related artifacts. These compilation artifacts are widely used in server-side inference deployment scenarios and support inference execution in non-Python environments. Click the [AOTInductor official documentation](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/torch.compiler_aot_inductor.html) for details.|
| MegaCache | Used to uniformly save and restore the multi-level caches generated during model compilation, reducing the time consumed by repeatedly performing graph capture, dynamic graph analysis, code generation, kernel compilation, and autotune during model cold start. It provides end-to-end cache reuse capability for torch.compile compilation scenarios. Click the [PyTorch compilation cache tutorial](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html) for the PyTorch official details.|
| Core partitioning/core limiting | Used to partition the computing cores (Cube Core and Vector Core) of an NPU card. For example, with export NPU_DEVICE_LIMIT='14,28', 14 Cube Cores and 28 Vector Cores are partitioned as the currently available computing cores. In this case, the operators involved in a computation graph (ACLNN operators, hand-written Triton operators, automatically fused Triton operators, and Catlass operators) can use at most these limited computing cores.|

## Usage Instructions

When you read this document for the first time, it is recommended that you read the following table first to quickly learn the Inductor-Ascend installation method, quick start samples, feature and tuning configuration, and performance analysis and optimization.

| Usage scenario | Operation index |
| ------ |---------------------------------------------------------------------------------|
| 1. Environment preparation and installation | [Installation](../installation/installation.md)                                           |
| 2. Quick start| [Getting started](../getting_started/getting_started.md)                                     |
| 3. torch.compile API details | [torch.compile API](../torch_compile_api/torch_compile_api.md)                  |
| 4. Feature and tuning configuration | [Features/Tuning](../feature)                                                             |
| 5. Performance analysis and optimization | [Performance analysis/optimization](../profiling/profiling_performance.md) |
| 6. Troubleshooting and feedback | [Troubleshooting/Feedback](../troubleshooting/reporting_issues.md)                                                                  |
