# INDUCTOR\_ASCEND\_SYMBOLIC\_GROUP\_AUTOTUNE

## Feature Description

Use this environment variable to control whether to enable dynamic shape grouped autotune.

After it is enabled, for Triton kernels that have dynamic shape axes, Inductor-Ascend divides the runtime shapes into different groups (buckets) based on shape characteristics (such as the dimension length). Each group uses a representative shape to perform a single autotune benchmark, and the runtime selects the corresponding config according to the group that the actual shape belongs to. Compared with autotuning each shape separately, it significantly reduces the repeated compilation and tuning overhead in dynamic shape scenarios, achieving "tune once, reuse for multiple shapes".

- The default value is "0": grouped autotune is disabled.
- Set to "1", "true", or "yes": grouped autotune is enabled.

## Configuration Example

```bash
export INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE=1
```

## Usage Constraints

- It applies only to Triton kernels with dynamic shape axes; the behavior of static shape kernels is unaffected.
- It applies only to pointwise, reduction, and persistent_reduction template kernels. The template types that participate in tuning can be controlled through `INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES`.
- This variable is currently a grayscale switch. When the grouping plan is not supported or the memory usage of the grouped benchmark exceeds the budget (controlled by `INDUCTOR_ASCEND_SYMBOLIC_GROUP_MAX_BENCHMARK_MEMORY_RATIO`), it automatically falls back to the normal autotune process.

## Supported Models

<term>Ascend 950PR&950DT products</term>
