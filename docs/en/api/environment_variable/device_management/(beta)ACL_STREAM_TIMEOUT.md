# \(beta\) ACL\_STREAM\_TIMEOUT

> [!NOTICE]  
> This feature is still in the experimental stage. Use it with caution.

## Function Description

This environment variable configures the timeout waiting time for NPU stream synchronization. If tasks on the stream do not complete within the set timeout, the synchronization interface returns a timeout error, preventing the process from hanging indefinitely due to abnormal tasks.

The unit of the timeout is ms. The values are described as follows:

- -1: Indicates waiting indefinitely until the tasks on the stream complete.
- \\[1, 2147483647\\]: Indicates a specific timeout.

The default value is -1.

This environment variable is provided by TorchNPU. PyTorch has no directly corresponding environment variable.

## Configuration Example

```bash
export ACL_STREAM_TIMEOUT=300000
```

## Usage Constraints

- This environment variable depends on the ACL runtime interface aclrtSynchronizeStreamWithTimeout.
- This environment variable takes effect only in CANN 6.0.1 and later versions. If the version does not meet the requirement, stream synchronization falls back to the indefinite waiting mode, and this environment variable is invalid.
- This environment variable applies only to the timeout waiting of stream synchronization. For the timeout of device-level synchronization, see [ACL\_DEVICE\_SYNC\_TIMEOUT](ACL_DEVICE_SYNC_TIMEOUT.md). The two configurations are independent of each other.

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
