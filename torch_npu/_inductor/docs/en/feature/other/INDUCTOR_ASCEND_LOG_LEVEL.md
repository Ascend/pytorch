# INDUCTOR_ASCEND_LOG_LEVEL

## Feature Description

Sets the Inductor Ascend log level to control the verbosity of log output. The default value is WARNING. The setting is case-insensitive and is automatically converted to uppercase.

| Value | Description |
|---|---|
| DEBUG | Sets the log level to DEBUG and outputs the most detailed debugging information |
| INFO | Sets the log level to INFO and outputs general information |
| WARNING | Sets the log level to WARNING and outputs warning information (default) |
| ERROR | Sets the log level to ERROR and outputs only error information |
| CRITICAL | Sets the log level to CRITICAL and outputs only critical error information |

## Configuration Example

```bash
export INDUCTOR_ASCEND_LOG_LEVEL=DEBUG
```

## Usage Constraints

None

## Supported Models

<term>Ascend 950DT products</term>
