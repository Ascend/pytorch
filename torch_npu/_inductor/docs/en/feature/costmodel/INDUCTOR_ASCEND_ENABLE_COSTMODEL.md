# INDUCTOR_ASCEND_ENABLE_COSTMODEL

## Function

Controls whether to enable the CostModel prefiltering feature of Inductor-Ascend. The default value is 0.

After it is enabled, Inductor-Ascend generates TTIR for each candidate config before precompile in the Triton backend and calls the CostModel backend of Triton-Ascend to predict latency. The prediction results are used to reorder and filter candidate configs, reducing the number of subsequent compilations and measured profiling operations.

| Value | Description |
|---|---|
| Not set, 0, false, no | Disables CostModel prefiltering (default value) |
| 1, true, yes | Enables CostModel prefiltering |

## Configuration Example

```shell
export INDUCTOR_ASCEND_ENABLE_COSTMODEL=1
```

## Usage Constraints

- This feature only affects scenarios where the Triton backend has multiple candidate configs. CostModel is not called when the number of configs is less than or equal to 1.
- CostModel is used to prefilter configs and does not replace subsequent compilation and measured profiling. The final available configs still follow the precompile and subsequent autotune results.
- If the CostModel backend is unavailable, returns abnormal results, or has no valid prediction results, CostModel prefiltering is skipped and the original config set is used.
- Enabling this feature requires that the current environment has the Triton-Ascend package containing the CostModel backend installed.

## Supported Models

<term>Ascend 950DT products</term>
