# TORCHINDUCTOR_MAX_AUTOTUNE (same as the community)

## Feature Description

This environment variable controls whether to enable the max autotune function. It is consistent with the community.

"0" means disabled, and "1" means enabled.

The default configuration is TORCHINDUCTOR_MAX_AUTOTUNE="0".

## Configuration Sample

Enable the max autotune function:

```shell
export TORCHINDUCTOR_MAX_AUTOTUNE=1
```

Disable the max autotune function:

```shell
export TORCHINDUCTOR_MAX_AUTOTUNE=0
```

## Usage Constraints

None

## Supported Models

<term>Ascend 950PR&950DT products</term>
