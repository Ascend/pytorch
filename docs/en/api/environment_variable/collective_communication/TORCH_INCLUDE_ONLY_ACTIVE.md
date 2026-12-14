# TORCH\_INCLUDE\_ONLY\_ACTIVE

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether monitoring dumps, pipe dumps, and the extra dump at the Watchdog exception exit contain only FR communication entries that have not been observed as complete.

This variable is read when the corresponding dump request is handled. You are advised to set it before starting the training process. This variable does not affect the start and stop of FR recording, nor does it delete completed entries from the buffer; it affects only the output of the current dump.

- 0: Outputs all available entries in the buffer.
- 1: Filters out entries observed as complete and retains only active entries.

The default value is 0.

> [!NOTE]
>
> - After filtering is enabled, if all communications are complete, the `entries` in the dump may be empty. This situation does not mean that FR is disabled or that file generation failed.
> - Offline matching tools require context. When troubleshooting operation order and cross-rank mismatches, you are advised to keep the default value 0 to avoid filtering out completed corresponding operations. Because filtering is based on the device completion status observed by the recorder, it cannot be used alone to determine the cause of a communication fault.

## Configuration Example

```bash
export TORCH_INCLUDE_ONLY_ACTIVE=1
```

## Usage Constraints

None

## Supported Products

<!-- npu="910" id1 -->
- <term>Atlas training products</term>
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 training products</term>
<!-- end id3 -->
<!-- npu="950" id4 -->
- <term>Ascend 950DT products</term>
<!-- end id4 -->
