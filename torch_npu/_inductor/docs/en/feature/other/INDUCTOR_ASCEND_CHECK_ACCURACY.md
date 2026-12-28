# INDUCTOR_ASCEND_CHECK_ACCURACY

## Feature Description

Enables the Triton backend accuracy comparison tool and dumps single-operator test cases. When it is enabled, the INDUCTOR_ASCEND_DUMP_FX_GRAPH feature is automatically enabled. The default value is empty.

| Value | Description |
|---|---|
| Not set or empty | Disables the accuracy comparison tool (default) |
| 1, true, yes, and so on | Enables the accuracy comparison tool |

## Configuration Example

```bash
export INDUCTOR_ASCEND_CHECK_ACCURACY=1
```

## Usage Constraints

- Enabling the accuracy comparison tool affects compilation efficiency. It is recommended that you use it only for debugging and accuracy verification.
- When this variable is enabled, the INDUCTOR_ASCEND_DUMP_FX_GRAPH feature is automatically enabled.

## Supported Models

<term>Ascend 950DT products</term>
