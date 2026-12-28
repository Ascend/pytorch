# TORCHINDUCTOR_NDDMA

## Feature Description

This feature enables the in-flight transpose capability of Triton-Ascend load. On the Atlas A2 products and Atlas A3 products generations, enabling this feature has no impact on performance. On the Ascend 950DT products generation, the system accelerates transposition through the underlying NDDMA feature, which yields a clear transpose performance gain. The default value is set automatically according to the chip version: "1" for the Ascend 950DT products generation and "0" for other generations.

| Value | Description |
|---|---|
| "0" | Disables the NDDMA feature |
| "1" | Enables the NDDMA feature |

## Configuration Example

```bash
export TORCHINDUCTOR_NDDMA=1
```

## Usage Constraints

- On the Atlas A2 products and Atlas A3 products generations, enabling this feature has no impact on performance.
- On the Ascend 950DT products generation, enabling this feature can significantly improve the performance of Triton operators that require transposition.

## Supported Models

<term>Ascend 950DT products</term>
