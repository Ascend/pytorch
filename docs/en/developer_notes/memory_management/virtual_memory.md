# Virtual Memory

## Introduction

The virtual memory management mechanism primarily separates the concepts of address and memory. By configuring the environment variable `PYTORCH_NPU_ALLOC_CONF` or modifying the `expandable_segments` attribute of the `torch.npu.memory._set_allocator_settings` interface, you can enable the virtual memory management mechanism. This mechanism allows PyTorch to manage the mapping between virtual memory and physical memory, and permits multiple allocations of contiguous memory. By constructing expandable memory segments and dynamically adjusting memory block sizes, it can effectively reduce memory fragmentation. For models with significant memory fragmentation, it can lower device memory usage.

As shown in [Figure 1](#figure1), through the interfaces provided by the underlying layer, a large block of virtual address space can be reserved in advance as a memory block. As users continuously request memory, they can obtain memory blocks at contiguous addresses, each mapped to physical memory at different addresses. When memory is released, memory blocks at contiguous addresses can be merged into a single memory block.

**Figure 1**  Virtual address and physical memory mapping  <a id="figure1"></a>  
![Schematic diagram of virtual address and physical memory mapping: a reserved large contiguous virtual address block is mapped to different physical memory blocks and can be merged after release](../../figures/mapping_between_virtual_addresses_and_physical_memory.png)

## Application Scenarios

Consider using this feature when an Out Of Memory (OOM) error occurs during training, or when you want to reduce the memory footprint of a model.

## Usage Guide

Choose one of the following methods:

- Set the environment variable PYTORCH\_NPU\_ALLOC\_CONF=expandable\_segments:<value\>. For details on using this environment variable, see the "[PYTORCH\_NPU\_ALLOC\_CONF](../../api/environment_variable/memory_management/PYTORCH_NPU_ALLOC_CONF.md)" section in Environment Variables.
- Modify the `expandable_segments` attribute value in the `torch.npu.memory._set_allocator_settings("expandable_segments: <value>")` API.

    The value can be True or False. The default is False.

    - When set to True, this setting instructs the caching allocator to create specific memory block allocations that can be expanded later, so that it can better handle scenarios where the memory usage size changes frequently.

    - When set to False, the memory pool expandable segments feature is disabled, and the original memory allocation method is used.

## Usage Examples

- A usage example of `PYTORCH_NPU_ALLOC_CONF` is shown below.

    Enable the virtual memory mechanism:

    ```shell
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    ```

    Disable the virtual memory mechanism:

    ```shell
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
    ```

- A usage example of `torch.npu.memory._set_allocator_settings` is shown below.

    Enable the virtual memory mechanism:

    ```Python
    torch.npu.memory._set_allocator_settings("expandable_segments:True")
    ```

    Disable the virtual memory mechanism:

    ```Python
    torch.npu.memory._set_allocator_settings("expandable_segments:False")
    ```

## Constraints

- The `expandable_segments` feature requires Ascend HDK 23.0.0 or later.
- `torch.npu.memory._set_allocator_settings` is supported only on PyTorch 2.6.0 or later.
- This section uses `expandable_segments` to configure virtual memory. At runtime, `max_split_size_mb`, `max_non_split_rounding_mb`, `release_lock_on_npumalloc`, `throw_on_npumalloc_oom`, `per_process_memory_fraction`, `pinned_max_round_threshold_mb`, and `pinned_max_cached_size_mb` can also be configured.
