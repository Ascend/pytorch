# INDUCTOR_ASCEND_DUMP_FX_GRAPH

## Feature Description

The dump feature is used for debugging and troubleshooting single-operator test cases. When INDUCTOR_ASCEND_CHECK_ACCURACY is enabled, this feature is automatically enabled. The default value is empty.

| Value | Description |
|---|---|
| Not set or empty | Disables fx graph dump (default) |
| 1, true, yes, and so on | Enables fx graph dump |

## Configuration Example

```bash
export INDUCTOR_ASCEND_DUMP_FX_GRAPH=1
```

## Usage Constraints

- Enabling the dump feature generates extra files and consumes disk space. It is recommended that you use it only for debugging and troubleshooting.
- When INDUCTOR_ASCEND_CHECK_ACCURACY is enabled, this feature is automatically enabled.

## Supported Models

<term>Ascend 950DT products</term>
