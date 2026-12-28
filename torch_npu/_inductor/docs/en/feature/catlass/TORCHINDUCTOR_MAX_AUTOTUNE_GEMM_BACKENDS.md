# TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS (same as the community)

## Feature Description

Specifies which backends max autotune can try. This environment variable is consistent with the environment variable that settings the tryable backends of max autotune in the community.

To try the Catlass backend, configure "CATLASS" in this environment variable.

The default configuration is TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS="ATEN,TRITON,CPP", which is the community's default configuration.

## Configuration Sample

Try to use the ATEN and CATLASS backends in max autotune.

```shell
export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS="CATLASS,ATEN"
```

## Usage Constraints

None

## Supported Models

<term>Ascend 950PR&950DT products</term>
