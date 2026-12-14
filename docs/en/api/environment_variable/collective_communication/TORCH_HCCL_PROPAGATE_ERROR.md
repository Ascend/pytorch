# TORCH\_HCCL\_PROPAGATE\_ERROR

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether to propagate and check the source of remote errors through the process group Store. The default value is 0 in TorchNPU 2.15.0.

- Set to "0": does not enable this remote error propagation and check path.

- Set to "1": the Watchdog sends the error source during Work error handling; other ranks that enable this option check the Store and record the remote error.

The receiving end checks this remote error signal only when the process group error state is still `SUCCESS`. If the signal is found, it sets the state to `REMOTE_ERROR` and prints the source rank.

The Watchdog can check remote errors during polling even if there is no pending Work. This path does not depend on the heartbeat monitoring thread being started.

> [!NOTE]
>
> - Signals are distinguished by process group name. The error source written by the current implementation is the rank within that process group, and it should not be directly used as a device ID, a `LOCAL_RANK`, or the global rank of an arbitrary subgroup.
> - `REMOTE_ERROR` indicates that an error reported by another rank is known. It does not prove that the local device has the same fault. When troubleshooting, you should first look for the earliest error on the source rank.
> - Set it before creating process groups, and you are advised to configure it uniformly on each rank.
> - Propagation and checking depend on the availability of the process group Store. If a process exits before sending the signal, or if the Store access fails, it cannot be guaranteed that the remote end learns of the error.

## Configuration Example

Configure the following before each rank participating in the process group starts:

```bash
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_PROPAGATE_ERROR=1
```

When the receiving end detects a remote error, the log may contain:

```text
remote error detected from rank: 1
```

## Usage Constraints

This environment variable takes effect only in TorchNPU 2.15.0 and later versions.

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
