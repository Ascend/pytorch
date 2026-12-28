# TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS (same as community)

## Function Description

Specifies which backends max autotune can try. This environment variable is consistent with the community environment variable for setting the backends that max autotune can try.

The default configuration is TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS="ATEN,TRITON,CPP", which is the community default configuration.

## Configuration Example

Only try the TRITON backend in max autotune.

```shell
export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS="TRITON"
```

## Constraints

None

## Supported Models

<term>Ascend 950DT products</term>
