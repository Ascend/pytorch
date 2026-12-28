# INDUCTOR_ASCEND_COSTMODEL_RATIO

## Function

Controls the ratio of configs retained after CostModel prefiltering. The default value is 0.25.

After CostModel is enabled, Inductor-Ascend sorts candidate configs based on the predicted latency returned by CostModel and retains a portion of configs with the shortest latency for the subsequent precompile process. This variable controls the retention ratio, and its value range is (0, 1]. When the value is less than or equal to 0 or greater than 1, it falls back to the default value 0.25.

| Value | Description |
|---|---|
| Not set | Uses the default value 0.25 |
| (0, 1) | Retains the configs with shorter latency in the CostModel prediction results by ratio |
| 1 | Does not perform CostModel prefiltering |

## Configuration Example

```shell
export INDUCTOR_ASCEND_ENABLE_COSTMODEL=1
export INDUCTOR_ASCEND_COSTMODEL_RATIO=0.25
```

## Usage Constraints

- This variable takes effect only when `INDUCTOR_ASCEND_ENABLE_COSTMODEL=1`.
- The smaller the retention ratio, the fewer configs there are for subsequent compilation and measured profiling, and the lower the first compilation overhead typically is, but the actual optimal config may be missed.
- If none of the configs selected by CostModel compile successfully, Inductor-Ascend uses the configs filtered out by CostModel for fallback compilation.

## Supported Models

<term>Ascend 950DT products</term>
