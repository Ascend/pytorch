# TORCHINDUCTOR_NPU_CATLASS_DIR (same as the community TORCHINDUCTOR_CUTLASS_DIR)

## Function Description

Specifies the path of the Catlass library in the environment. This environment variable stays consistent with the community CUTLASS library path, and the community environment variable is TORCHINDUCTOR_CUTLASS_DIR.

If the path is configured incorrectly, a WARNING message appears, and the feature of importing the Catlass backend is skipped.

When it is not set, the default is `third_party/catlass` one level above the torch installation directory (that is, `<*torch installation directory*>/../third_party/catlass`); if catlass_cppgen is already installed in the environment, the path where it is located is used first.

## Configuration Example

Set the Catlass library path to /path/to/catlass/dir:

```shell
export TORCHINDUCTOR_NPU_CATLASS_DIR="/path/to/catlass/dir"
```

## Usage Constraints

None

## Supported Models

<term>Ascend 950PR&950DT products</term>
