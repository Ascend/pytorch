# Inductor Feature Support

## Overview

This document summarizes the features currently supported by Inductor-Ascend, to help you confirm the capability boundaries before model migration and tuning. VV fusion refers to fusion among multiple Vector operations, and CV fusion refers to fusion between a Cube operation (such as matrix multiplication) and the preceding and following Vector operations.

The table lists only the features that torch_npu currently supports. Support does not mean that any combination of model, shape, data type, and backend requires no verification. For device models, data types, Wrapper forms, and other restrictions, refer to the corresponding feature documents.

## Supported Features

<table border="1" cellspacing="0" cellpadding="6" style="border-collapse: collapse;">
  <tr>
    <th colspan="2" style="text-align:center; vertical-align:middle;">Architecture Element</th>
    <th style="text-align:center; vertical-align:middle;">Feature</th>
    <th style="text-align:center; vertical-align:middle;">Functional Objective</th>
  </tr>
  <tr>
    <td colspan="2" style="text-align:center; vertical-align:middle;">Graph optimization</td>
    <td style="text-align:center; vertical-align:middle;">Optimizes the original graph (equivalent replacement/redundancy elimination, pattern match)</td>
    <td style="text-align:center; vertical-align:middle;">Applies the corresponding rule-based operations on the original graph when enabled FX graph optimization rules are matched</td>
  </tr>
  <tr>
    <td rowspan="7" style="text-align:center; vertical-align:middle;">VV fusion</td>
    <td style="text-align:center; vertical-align:middle;">Discrete memory access</td>
    <td style="text-align:center; vertical-align:middle;">gather/scatter type</td>
    <td style="text-align:center; vertical-align:middle;">Enables gather/scatter/index/index_select/index_put through simt_template(simd) and simt_only</td>
  </tr>
  <tr>
    <td rowspan="2" style="text-align:center; vertical-align:middle;">Continuous memory access</td>
    <td style="text-align:center; vertical-align:middle;">Memory access linearization</td>
    <td style="text-align:center; vertical-align:middle;">Converts non-continuous access to continuous access and enables simd DMA whole-block transfer</td>
  </tr>
  <tr>
    <td style="text-align:center; vertical-align:middle;">cat fusion</td>
    <td style="text-align:center; vertical-align:middle;">Supports the pointwise_cat and concat kernels</td>
  </tr>
  <tr>
    <td rowspan="2" style="text-align:center; vertical-align:middle;">Fusion rule</td>
    <td style="text-align:center; vertical-align:middle;">combo kernel (horizontal fusion)</td>
    <td style="text-align:center; vertical-align:middle;">Merges element-wise or reduction operators that meet fusion conditions and do not depend on each other into the same Triton Kernel, reducing the number of operator launches</td>
  </tr>
  <tr>
    <td style="text-align:center; vertical-align:middle;">welford reduction</td>
    <td style="text-align:center; vertical-align:middle;">Accumulates the statistics required for computing the mean and variance in a single reduction, used to optimize some normalization operators</td>
  </tr>
  <tr>
    <td rowspan="2" style="text-align:center; vertical-align:middle;">Basic capability</td>
    <td style="text-align:center; vertical-align:middle;">Dynamic shape symbolization</td>
    <td style="text-align:center; vertical-align:middle;">Supports one-dimensional/multi-dimensional dynamic shapes</td>
  </tr>
  <tr>
    <td style="text-align:center; vertical-align:middle;">AutoTiling &amp; Autotune</td>
    <td style="text-align:center; vertical-align:middle;">Supports automatic tiling generation for VV fusion operators and can select executable tilings</td>
  </tr>
  <tr>
    <td rowspan="5" style="text-align:center; vertical-align:middle;">CV fusion</td>
    <td style="text-align:center; vertical-align:middle;">Matmul type</td>
    <td style="text-align:center; vertical-align:middle;">Triton-based</td>
    <td style="text-align:center; vertical-align:middle;">Supports template generation and epilogue fusion for mm/addmm/bmm</td>
  </tr>
  <tr>
    <td rowspan="2" style="text-align:center; vertical-align:middle;">FlexAttention</td>
    <td style="text-align:center; vertical-align:middle;">MaskMod (Triton-based)</td>
    <td style="text-align:center; vertical-align:middle;">Supports user-defined mask_mod functions and generates a Triton-based template DSL</td>
  </tr>
  <tr>
    <td style="text-align:center; vertical-align:middle;">ScoreMod (Triton-based)</td>
    <td style="text-align:center; vertical-align:middle;">Supports user-defined score_mod functions and generates a Triton-based template DSL</td>
  </tr>
  <tr>
    <td rowspan="2" style="text-align:center; vertical-align:middle;">Basic capability</td>
    <td style="text-align:center; vertical-align:middle;">Dynamic shape symbolization</td>
    <td style="text-align:center; vertical-align:middle;">Supports one-dimensional/multi-dimensional dynamic shapes</td>
  </tr>
  <tr>
    <td style="text-align:center; vertical-align:middle;">AutoTiling &amp; Autotune</td>
    <td style="text-align:center; vertical-align:middle;">Supports automatic tiling generation for CV fusion operators and can select executable tilings</td>
  </tr>
  <tr>
    <td rowspan="2" style="text-align:center; vertical-align:middle;">Operator invocation</td>
    <td colspan="2" style="text-align:center; vertical-align:middle;">PythonWrapper</td>
    <td style="text-align:center; vertical-align:middle;">Generates the Python Wrapper for launching Triton operators</td>
  </tr>
  <tr>
    <td colspan="2" style="text-align:center; vertical-align:middle;">CppWrapper</td>
    <td style="text-align:center; vertical-align:middle;">Generates CppWrapper code for launching Triton operators</td>
  </tr>
  <tr>
    <td rowspan="3" style="text-align:center; vertical-align:middle;">Deployment</td>
    <td colspan="2" style="text-align:center; vertical-align:middle;">MegaCache</td>
    <td style="text-align:center; vertical-align:middle;">Supports saving and loading compilation caches. When the hardware model and software compilation environment are consistent, the cache can be reused across processes or machines to reduce repeated compilation</td>
  </tr>
  <tr>
    <td colspan="2" style="text-align:center; vertical-align:middle;">AOTI</td>
    <td style="text-align:center; vertical-align:middle;">Exports the model and compilation artifacts to a pt2 file, and loads them and performs inference through C++ on the inference server</td>
  </tr>
  <tr>
    <td colspan="2" style="text-align:center; vertical-align:middle;">Core partitioning/limiting</td>
    <td style="text-align:center; vertical-align:middle;">Supports core partitioning/limiting according to cube_core_num and vector_core_num, and supports multi-instance inference to achieve high throughput</td>
  </tr>
</table>

## Usage Suggestions

1. For the features listed in the table, you still need to confirm the coverage range in combination with the target model and prepare a corresponding fallback path.
2. For the installation dependencies, switches, and usage constraints of each feature, refer to the corresponding documents. Do not interpret "available at runtime" as "all optimization paths are supported".
