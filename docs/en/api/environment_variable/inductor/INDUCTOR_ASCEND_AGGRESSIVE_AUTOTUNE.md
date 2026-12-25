# INDUCTOR\_ASCEND\_AGGRESSIVE\_AUTOTUNE

## Function Description

Controls whether to enable aggressive autotuning on the Ascend backend, with a default value of "0".

- Default value "0": disables aggressive autotuning.
- Set to "1": enables aggressive autotuning, which performs batch performance measurement of candidate kernels on supported tuning paths.

## Configuration Example

```bash
export INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE=1
```

## Usage Constraints

None

## Supported Products

<!-- npu="950" id1 -->
<term>Ascend 950DT products</term>
<!-- end id1 -->
