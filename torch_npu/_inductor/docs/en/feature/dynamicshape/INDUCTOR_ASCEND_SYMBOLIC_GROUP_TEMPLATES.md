# INDUCTOR\_ASCEND\_SYMBOLIC\_GROUP\_TEMPLATES

## Feature Description

Use this environment variable to configure the list of template types that participate in dynamic shape grouped autotune. Separate multiple templates with commas. The default value is `pointwise,reduction,persistent_reduction`.

After `INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE=1` is set to enable grouped autotune, only the template kernels in the list use the grouped autotune process, while the remaining template kernels still use the normal autotune process. This provides grayscale control over the range of kernels that participate in grouped autotune.

- When not configured: uses the default value `pointwise,reduction,persistent_reduction`, which means the three template kernel types all participate in grouped autotune, equivalent to no range restriction.
- Configured as `pointwise`: elementwise template kernels participate in grouped autotune.
- Configured as `reduction`: reduction template kernels participate in grouped autotune.
- Configured as `persistent_reduction`: persistent reduction template kernels participate in grouped autotune.

## Configuration Example

Enable grouped autotune only for pointwise template kernels:

```bash
export INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE=1
export INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES=pointwise
```

## Usage Constraints

- This variable takes effect only when `INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE=1`.
- The value must be any combination of `pointwise`, `reduction`, and `persistent_reduction`; other values are ignored.
- This variable is currently a grayscale switch used to control the rollout scope of grouped autotune.

## Supported Models

<term>Ascend 950PR&950DT products</term>
