# TORCHINDUCTOR_CATLASS_ENABLED_OPS (same as the community TORCHINDUCTOR_CUTLASS_ENABLED_OPS)

## Feature Description

Catlass can operate on matrix multiplication operators. This environment variable is consistent with the community, where the environment variable is TORCHINDUCTOR_CUTLASS_ENABLED_OPS.

The currently supported operator types are:
mm,addmm,bmm,grouped_mm

The default configuration is TORCHINDUCTOR_CATLASS_ENABLED_OPS="mm,addmm,bmm".

## Configuration Sample

Try to enable the Catlass backend for mm, addmm, bmm, and grouped_mm:

```shell
export TORCHINDUCTOR_CATLASS_ENABLED_OPS="mm,addmm,bmm,grouped_mm"
```

## Usage Constraints

None

## Supported Models

<term>Ascend 950PR&950DT products</term>
