# TORCH\_HCCL\_PROPAGATE\_ERROR

## Function Description

When using HCCL as the communication backend, this environment variable controls whether to propagate and check remote error sources through the process group Store. The default value is 0 in TorchNPU 2.15.0.

- When set to "0": This remote error propagation and check path is not enabled.

- When set to "1": The Watchdog sends the error source during Work error handling; other ranks that enable this option check and record remote errors through the Store.

The receiving end checks this remote error signal only when the process group error status is still `SUCCESS`. Once the signal is found, it sets the status to `REMOTE_ERROR` and prints the source rank.

The Watchdog can also check remote errors during polling even when there is no pending Work. This path does not depend on the heartbeat monitoring thread being started.

> [!NOTE]
>
> - Signals are distinguished by process group name. The error source written by the current implementation is the rank in this process group and should not be directly used as a device number, `LOCAL_RANK`, or the global rank of any subgroup.
> - `REMOTE_ERROR` indicates that an error from another rank is known and does not prove that the local device has the same fault. When troubleshooting, prioritize finding the earliest error of the source rank.
> - Set this environment variable before the process group is created. You are advised to configure it uniformly on each Rank.
> - Propagation and checking depend on the availability of the process group Store. If a process exits before sending the signal, or the Store access fails, remote ends are not guaranteed to learn about the error.

## Configuration Example

The example sets [TORCH_HCCL_BLOCKING_WAIT](./TORCH_HCCL_BLOCKING_WAIT.md) to `0`, so that the HCCL process group uses Watchdog to handle and propagate Work errors. Configure this variable before each rank participating in the process group starts:

```bash
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_PROPAGATE_ERROR=1
```

When the receiving end detects a remote error, the logs may contain:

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
