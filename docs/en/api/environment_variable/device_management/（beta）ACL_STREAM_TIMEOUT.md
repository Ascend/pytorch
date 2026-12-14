# \(beta\) ACL\_STREAM\_TIMEOUT

> [!NOTICE]
> This feature is in the experimental stage. Use it with caution.

## Function Description

This environment variable configures the timeout for NPU stream synchronization. If a task on the stream is not completed within the configured timeout, the synchronization API returns a timeout error, preventing the process from hanging indefinitely due to an abnormal task.

The timeout unit is ms, and the value description is as follows:

- `-1`: Wait indefinitely until the task on the stream is completed.
- `[1, 2147483647]`: The specific timeout duration.

The default value is -1.

This environment variable is provided by TorchNPU. PyTorch has no directly corresponding environment variable.

## Configuration Example

```bash
export ACL_STREAM_TIMEOUT=300000
```

## Usage Constraints

- This environment variable depends on the ACL runtime API `aclrtSynchronizeStreamWithTimeout`.
- This environment variable takes effect only in CANN 6.0.1 or later. If the CANN version does not meet the requirement, stream synchronization falls back to the indefinite wait mode, and this environment variable becomes invalid.
- This environment variable applies only to the timeout wait for stream synchronization. For the timeout of device-level synchronization, see [ACL\_DEVICE\_SYNC\_TIMEOUT](ACL_DEVICE_SYNC_TIMEOUT.md). The two configurations are independent of each other.

## Supported Products

<!-- npu="910b" id1 -->
- <term>Atlas A2 training products</term>
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT products</term>
<!-- end id3 -->
