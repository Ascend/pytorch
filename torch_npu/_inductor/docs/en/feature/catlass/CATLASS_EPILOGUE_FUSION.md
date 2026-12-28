# CATLASS_EPILOGUE_FUSION (same as the community CUTLASS_EPILOGUE_FUSION)

## Feature Description

Controls whether to enable Catlass CV fusion. It is consistent with the community, where the environment variable is CUTLASS_EPILOGUE_FUSION.

"0" means disabled, and "1" means enabled.

The default configuration is CATLASS_EPILOGUE_FUSION="0".

## Configuration Sample

Enable the Catlass CV fusion function:

```shell
export CATLASS_EPILOGUE_FUSION=1
```

Disable the Catlass CV fusion function:

```shell
export CATLASS_EPILOGUE_FUSION=0
```

## Usage Constraints

None

## Supported Models

<term>Ascend 950PR&950DT products</term>
