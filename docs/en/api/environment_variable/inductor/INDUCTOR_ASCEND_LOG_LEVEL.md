# INDUCTOR\_ASCEND\_LOG\_LEVEL

## Function Description

This environment variable configures the log level of the Inductor module, controlling the verbosity of log output.

- Default value `WARNING`: outputs warning information.
- Set to `DEBUG`: outputs the most detailed debugging information.
- Set to `INFO`: outputs general information.
- Set to `ERROR`: outputs error information.
- Set to `CRITICAL`: outputs critical error information.

> [!NOTE]
>
> This environment variable is read and cached when the `torch_npu._inductor` module is initialized; changes made during runtime do not take effect.

PyTorch configures the log level through `torch._inductor.config.log_level`; TorchNPU provides the related configuration through this environment variable.

## Configuration Example

The following setting sets the log level of Ascend Inductor to `DEBUG`.

```bash
export INDUCTOR_ASCEND_LOG_LEVEL=DEBUG
```

## Usage Constraints

None

## Supported Products

<!-- npu="910" id1 -->
- <term>Atlas training products</term>
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950DT products</term>
<!-- end id2 -->
