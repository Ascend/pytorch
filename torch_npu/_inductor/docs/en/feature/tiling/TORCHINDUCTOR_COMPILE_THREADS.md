# TORCHINDUCTOR_COMPILE_THREADS (same as community)

## Function

Number of processes for concurrent compilation. The default value is 32, consistent with community logic. It controls the number of processes used to compile kernels concurrently. When the value is greater than 1, multi-process compilation is used.

## Configuration Example

```shell
export TORCHINDUCTOR_COMPILE_THREADS=32
```

## Constraints

None

## Supported Models

- <term>Atlas A2 inference products</term>
- <term>Atlas A3 inference products</term>
- <term>Ascend 950PR&950DT products</term>
