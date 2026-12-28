# NPU_DEVICE_LIMIT

## Feature Description

Partitions the compute cores (Cube Core and Vector Core) of an NPU card. For example, export NPU_DEVICE_LIMIT='14,28' partitions 14 Cube Cores and 28 Vector Cores as the currently available compute resources. In this case, the operators involved in a computation graph (AclNN operators, hand-written Triton operators, auto-fused Triton operators, and catlass operators) can use at most these limited compute cores.

This feature applies to small-shape model scenarios where the operator shape is small and cannot fully utilize the Cube Cores and Vector Cores, causing waste. Core splitting/limiting therefore supports simultaneous inference by multiple instances, that is, multiple operators running on the same NPU card at the same time.

| Value | Description |
|---|---|
| Example: '7,14' or '14,28' | Limit on the number of Cube and Vector cores |

## Configuration Example

```bash
export NPU_DEVICE_LIMIT='14,28'  
```

## Usage Constraints

- On the Atlas A2 products, Atlas A3 products, and Ascend 950DT products generations, the ratio of Cube to Vector is 1:2. Therefore, when you set NPU_DEVICE_LIMIT, it is recommended that the quantity ratio of Cube to Vector reaches 1:2.

- If the variable is not set, all Cube and Vector cores on the NPU are used by default.

## Supported Models

<term>Ascend 950DT products</term>
